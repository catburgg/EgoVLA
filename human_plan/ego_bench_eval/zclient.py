"""
WebSocket Client for Environment with Data Replay Support
"""

import os
import tqdm
import pickle
import random
import numpy as np
import cv2
import websockets.sync.client
import json
import torch
import pandas as pd
from collections import deque
from pathlib import Path
import av
from transformers import HfArgumentParser
from human_plan.vila_train.args import (
    VLATrainingArguments, VLAModelArguments, VLADataArguments
)

parser = HfArgumentParser((VLAModelArguments, VLADataArguments, VLATrainingArguments))
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--room_idx", type=int, default=None)
parser.add_argument("--table_idx", type=int, default=None)
parser.add_argument("--num_episodes", type=int, default=None)
parser.add_argument("--num_trials", type=int, default=None)
parser.add_argument("--result_saving_path", type=str, default=None)
parser.add_argument("--video_saving_path", type=str, default=None)
parser.add_argument("--save_frames", type=int, default=0)
parser.add_argument("--project_trajs", type=int, default=0)
parser.add_argument("--additional_label", type=str, default=None)
parser.add_argument("--websocket_url", type=str, default="ws://localhost:8765")
parser.add_argument("--replay_mode", action="store_true", help="Enable data replay mode (no environment)")
parser.add_argument("--replay_data_path", type=str, default=None, help="Path to pre-recorded episode data (pickle)")

def read_video_pyav(video_path):
    """
    使用 PyAV 读取视频，兼容 AV1/H.264 等格式
    返回: List[RGB PIL Image or np.ndarray]
    """
    frames = []
    container = av.open(video_path)
    
    for frame in container.decode(video=0):
        # 转为 RGB numpy array (H, W, C)
        img = frame.to_rgb().to_ndarray()
        # 转为 PIL 或直接用 numpy（根据 resize_img 输入要求）
        frames.append(img)
    
    container.close()
    return frames

class BaseClient:
    """Base client for WebSocket communication"""
    
    def __init__(self, server_url: str = "ws://localhost:8765"):
        self.server_url = server_url
        self.websocket = None
        self._connected = False
        self.env = None
        self.action_tensor = None
        self.cam_intrinsics = None
        
        # Configuration variables
        self.task_name = None
        self.room_idx = None
        self.table_idx = None
        self.randomize_idxes = None
        self.curr_random_idx = None
        self.task_name_short = None
        self.load_name = None
        self.episode_list = None
        self.hist_len = None
        self.padding = 0
        self.init_poses = None
        self.save_path = None
        self.smooth_weight = None
        self.hand_smooth_weight = None
        self.future_index = None
        self.data_args = None
        self.max_horizon = None
        self.save_frames = False
        self.project_trajs = False
        self.result_saving_path = None
        self.replay_mode = False  # Flag for replay mode
    
    def setup_config(self, task_args, data_args, model_args):
        """Setup all configuration variables"""
        self.task_name = task_args.task
        self.room_idx = task_args.room_idx
        self.table_idx = task_args.table_idx
        self.smooth_weight = model_args.smooth_weight
        self.hand_smooth_weight = model_args.hand_smooth_weight
        self.save_frames = task_args.save_frames
        self.project_trajs = task_args.project_trajs
        self.result_saving_path = task_args.result_saving_path
        self.data_args = data_args
        self.future_index = data_args.future_index
        self.replay_mode = task_args.replay_mode
        
        # Task config
        self.task_name_short = self.task_name[9:-3] if self.task_name else "unknown"
        self.load_name = self.task_name_short
        self.hist_len = data_args.predict_future_step * data_args.future_index
        self.cam_intrinsics = np.array([[488.6662, 0.0000, 640.0000], 
                                       [0.0000, 488.6662, 360.0000], 
                                       [0.0000, 0.0000, 1.0000]])
    
    def load_replay_data(self, data_path: str, video_path: str):
        """Load pre-recorded episode data from pickle file"""
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Replay data not found: {data_path}")
        
        data = pd.read_parquet(data_path)
        frames = read_video_pyav(video_path)
        self.replay_data = data
        self.replay_data['frames'] = frames
        
        print(f"Loaded replay data with {len(self.replay_data)} steps")
        self.max_horizon = min(self.max_horizon, len(self.replay_data))
    
    def connect(self):
        if not self._connected:
            self.websocket = websockets.sync.client.connect(
                self.server_url, 
                max_size=50 * 1024 * 1024,
                open_timeout=10,
                ping_timeout=60,
            )
            self._connected = True
    
    def disconnect(self):
        if self.websocket and self._connected:
            self.websocket.close()
            self._connected = False
    
    def infer(self, rgb_obs, env_results, task_name, config=None):
        """Call model inference via WebSocket"""
        if not self._connected:
            self.connect()
        
        # Handle both tensor and numpy inputs
        def to_list(x):
            if isinstance(x, torch.Tensor):
                return x.cpu().numpy().tolist()
            return x.tolist() if hasattr(x, "tolist") else x
        
        request = {
            "type": "inference",
            "rgb_obs": rgb_obs.tolist() if hasattr(rgb_obs, "tolist") else rgb_obs,
            "proprio": {
                "left_finger_tip": to_list(env_results["left_finger_tip_pos"]),
                "right_finger_tip": to_list(env_results["right_finger_tip_pos"]),
                "left_ee_pose": to_list(env_results["left_ee_pose"]),
                "right_ee_pose": to_list(env_results["right_ee_pose"]),
                "qpos": to_list(env_results["qpos"]),
                "cam_intrinsics": self.cam_intrinsics.tolist(),
            },
            "task_name": task_name,
        }
        if config:
            request["config"] = config
        
        self.websocket.send(json.dumps(request))
        response = json.loads(self.websocket.recv())
        return {
            "action": response.get("action", {}),
            "vis": response.get("vis", {})
        }
    
    def run_inference_loop(self, env_results, rgb_obs, frames_output_path, out):
        """Run main inference loop (works for both real env and replay)"""
        result = False
        
        total_steps = len(self.replay_data['frames'])
        for i in tqdm.tqdm(range(total_steps)):
            rgb_obs = self.replay_data["frames"][i]
            
            current_left_mano_ee_2d = self.replay_data["current_left_mano_ee_2d"][i]
            current_right_mano_ee_2d = self.replay_data["current_right_mano_ee_2d"][i]
            current_left_mano_trans = self.replay_data["current_left_mano_trans"][i]
            current_right_mano_trans = self.replay_data["current_right_mano_trans"][i]
            current_left_mano_rot = self.replay_data["current_left_mano_rot"][i]
            current_right_mano_rot = self.replay_data["current_right_mano_rot"][i]
            current_left_mano_parameters = self.replay_data["current_left_mano_parameters"][i]
            current_right_mano_parameters = self.replay_data["current_right_mano_parameters"][i]    

            # Build env_results structure
            env_results_step = {
                "frames": rgb_obs,
                "left_mano_ee_2d": current_left_mano_ee_2d,
                "right_mano_ee_2d": current_right_mano_ee_2d,
                "left_mano_trans": current_left_mano_trans,
                "right_mano_trans": current_right_mano_trans,
                "left_mano_rot": current_left_mano_rot,
                "right_mano_rot": current_right_mano_rot,
                "left_mano_parameters": current_left_mano_parameters,
                "right_mano_parameters": current_right_mano_parameters,
            }
            
            response = self.infer(
                rgb_obs, env_results_step, self.task_name,
                config={"input_hand_dof": self.data_args.input_hand_dof}
            )
            breakpoint()
            self.self.replay_data += 1
        
        return result, env_results


class EEFClient(BaseClient):
    """EEF client with IK solving (real environment only)"""
    
    def __init__(self, server_url: str = "ws://localhost:8765"):
        super().__init__(server_url)
    
    def infer(self, rgb_obs, env_results, task_name, config=None):
        """Call model inference and process EEF outputs"""
        response = super().infer(rgb_obs, env_results, task_name, config)
        return response


def main():
    model_args, data_args, training_args, task_args = parser.parse_args_into_dataclasses()
    
    # Create appropriate client based on mode
    if task_args.replay_mode:
        print("Running in REPLAY MODE - no environment will be created")
        client = BaseClient(task_args.websocket_url)
        client.replay_mode = True
    else:
        print("Running in REAL ENVIRONMENT MODE")
        client = EEFClient(task_args.websocket_url)
    
    # Setup configuration
    client.setup_config(
        task_args, data_args, model_args, 
        task_args.num_episodes, 
        task_args.video_saving_path, 
        task_args.additional_label
    )
    
    # Load replay data if in replay mode
    if task_args.replay_mode:
        if not task_args.replay_data_path:
            raise ValueError("--replay_data_path must be specified in replay mode")
        client.load_replay_data(task_args.replay_data_path)
    
    # Setup environment (no-op in replay mode)
    client.setup_env()
    
    # Connect to server
    client.connect()
    
    try:
        if task_args.replay_mode:
            # Single replay episode
            print(f"Running replay with {len(client.replay_data)} steps")
            env_results, rgb_obs, frames_output_path, out = client.reset()
            result, _ = client.run_inference_loop(env_results, rgb_obs, frames_output_path, out)
            client.save_results(None, None, result, env_results)
            out.release()
            print(f"Replay completed. Success: {result}")
        else:
            # Real environment evaluation
            for episode_idx in client.episode_list:
                for trial_idx in range(task_args.num_trials):
                    env_results, rgb_obs, frames_output_path, out = client.reset(episode_idx, trial_idx)
                    result, env_results = client.run_inference_loop(env_results, rgb_obs, frames_output_path, out)
                    client.save_results(episode_idx, trial_idx, result, env_results)
                    out.release()
                    print(f"Episode {episode_idx}, Trial {trial_idx}: {'SUCCESS' if result else 'FAILURE'}")
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()