import base64
from operator import le
from turtle import left
import numpy as np
import cv2
import torch
from collections import deque
from omegaconf import OmegaConf
from PIL import Image
import json
import pandas as pd
from typing import Dict
from transformers import HfArgumentParser
from scipy.spatial.transform import Rotation as R
# from llava.data.utils import (
#   norm_hand_dof,
#   denorm_hand_dof
# )

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework import build_framework
# from starVLA.dataloader.gr00t_lerobot.datasets import build_vlm_inputs, build_Qwen3_inputs, build_florence_inputs, get_processor
# from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn, collate_fn_Qwen3
from starVLA.dataloader.lerobot_datasets import get_vla_dataset
from starVLA.utils.rotation_convert import delta2abs, batched_rpy_to_R, batched_R_to_rpy

# from human_plan.utils.mano.forward import (
#    mano_forward_retarget
# )
# from human_plan.vila_eval.utils.load_model import load_model_eval
# from human_plan.ego_bench_eval.utils import (
#     process_proprio_input,
#     process_input,
#     # ik_eval_single_step,
#     model_infer,
#     get_language_instruction,
#     smooth_action,
#     repeat_action,
#     hand_actuation_net
# )
# from human_plan.dataset_preprocessing.utils.mano_utils import (
#   mano_to_inspire_mapping
# )
from human_plan.utils.nn_retarget import (
    HandActuationNet,
)
from human_plan.utils.nn_retarget_tomano import (
    infer_retarget_to_mano,
)
# from llava.data.utils import (
#   denorm_hand_dof
# )
from human_plan.vila_train.args import (
    VLATrainingArguments, VLAModelArguments, VLADataArguments
)
from human_plan.ego_bench_eval.utils_model_interface import (
    obtain_qpos_from_mano_keypoints,
)
from human_plan.dataset_preprocessing.otv_isaaclab.utils import (
  to_cam_frame,
  to_pose,
  pose_to_cam_frame
)

from human_plan.dataset_preprocessing.utils.mano_utils import (
  obtain_mano_pose_otv_inspire_single_step
)

from human_plan.utils.visualization import (
   project_points,
)

def unnormalize_actions(normalized_actions: np.ndarray, action_norm_stats: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Args:
        normalized_actions: shape (B, chunk, D) (chunk, D)
        action_norm_stats:
    Returns:
        actions
    """
    mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
    action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
    
    normalized_actions = np.clip(normalized_actions, -1, 1)
    
    actions = np.where(
        mask,
        (normalized_actions + 1) / 2 * (action_high - action_low) + action_low,
        normalized_actions,
    )
    
    return actions

def normalize_states(unnormalized_states: np.ndarray, state_norm_stats: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Args:
        normalized_actions: shape (B, chunk, D) (chunk, D)
        action_norm_stats:
    Returns:
        normalized_states
    """
    state_high, state_low = np.array(state_norm_stats["q99"]), np.array(state_norm_stats["q01"])
    # if state_high == state_low, set the value to state_high
    mask = state_high != state_low
    normalized_states = np.zeros_like(unnormalized_states)
    normalized_states[..., mask] = (unnormalized_states[..., mask] - state_low[..., mask]) / (state_high[..., mask] - state_low[..., mask]) * 2 - 1
    
    normalized_states[..., ~mask] = unnormalized_states[..., ~mask]
    normalized_states = np.clip(normalized_states, -1, 1)
    return normalized_states

CAM_AXIS_TRANSFORM = np.array([
    [0, -1, 0, 0],
    [0, 0, -1, 0],
    [1, 0, 0, 0],
    [0, 0, 0, 1]
])
def get_isaac_lab_cam_frame_change_mat():
  # Isaac Lab Convention WXYZ
  cam_quat = (0.66446, 0.24184, -0.24184, -0.664464)
  cam_quat_xyzw = (0.24184, -0.24184, -0.664464, 0.66446)
  cam_rotmat = R.from_quat(cam_quat_xyzw)
  cam_rotmat = cam_rotmat.as_matrix()

  gt_cam_quat = (0.9063077870366499, 0.0, 0.42261826174069944, 0.0)
  gt_cam_quat_xyzw = (0.0, 0.42261826174069944, 0.0, 0.9063077870366499, )
  gt_rotmat = R.from_quat(gt_cam_quat_xyzw)
  gt_rotmat = gt_rotmat.as_matrix()

  # relative_rotmat = np.eye(4)
  relative_rotmat = gt_rotmat @ np.linalg.inv(cam_rotmat)
  
  return relative_rotmat

ISAAC_LAB_CAMERA_FRAME_CHANGE = get_isaac_lab_cam_frame_change_mat()

main_cam_trans = np.array([0.09, 0.0, 1.7])
main_cam_quat_xyzw = (0.24184, -0.24184, -0.664464, 0.66446)
# main_cam_quat = (0.9063077870366499, 0.0, 0.42261826174069944, 0.0)
# main_cam_quat_xyzw = (0.0, 0.42261826174069944, 0.0, 0.9063077870366499, )
main_cam_rotmat = R.from_quat(main_cam_quat_xyzw)
main_cam_rotmat = main_cam_rotmat.as_matrix()

main_cam_transformation = np.eye(4)
main_cam_transformation[:3, :3] = ISAAC_LAB_CAMERA_FRAME_CHANGE @ main_cam_rotmat
main_cam_transformation[:3, -1] = main_cam_trans

def cam_frame_poses_to_world_frame(poses):
  poses = main_cam_transformation @ np.linalg.inv(CAM_AXIS_TRANSFORM) @ poses.reshape(-1, 4, 4)
  return poses
EEF_OFFSET = {
            "left_wrist": np.array([[0,-1,0,0],[-1,0,0,0],[0,0,-1,0],[0,0,0,1]]),
            "right_wrist": np.array([[0,-1,0,0],[-1,0,0,0],[0,0,-1,0],[0,0,0,1]])
        }
LANGUAGE_MAPPING = {
  "Pour-Balls": "pour balls in cup into bowl",
  "Pick-Place-Safe-Drawer": "Pick up object, place it in drawer and close drawer",
  "Stack-Cubes": "stack one cube on another cube",
  "Dump-Apple": "dump aplle into bowl",
  "Push-Box": "push box to the marker",
  "Sort-Cans": "Put sprite cans to the left box, and orange cans to the right box",
  "Sort-Cans-Old": "Put sprite cans to the left box, and orange cans to the right box",
  "Orient-Cube": "Orient the cube to the rotation as show in the observation",
  "Insert-Cans": "Insert cans into the boxes",
  "Close-Drawer": "Close the opened drawer",
  "Open-Drawer": "Open the closed drawer", 
  "Stack-Cubes-From-Drawer": "Open the closed drawer, and stack on cube on another cube on the desk",
  "Insert-And-Unload-Cans": "Insert the left can into the slot and insert the right can into the slot, unload the left cans andd then unload the right cans",
  "Insert-And-Unload-Cans-Old": "Insert the right can into the slot and insert the left can into the slot, unload the right cans andd then unload the left cans",
  "Orient-Pour-Balls": "Reorient the mug and pour balls in cup into bowl",
  "Press-Gamepad-Blue": "Press the blue button on the gamepad",
  "Press-Gamepad-Red": "Press the red button on the gamepad",
  "Press-Gamepad-Blue-Red": "Press the blue button on the gamepad then press the red button",
  "Flip-Mug": "Flip the mug",
  "Unload-Cans": "unload the right cans and then unload the left cans",
  "Press-Gamepad-Red-Blue": "Press the red button on the gamepad then press the blue button", 
  "Stack-Single-Cube": "stack right cube on the middle cube",
  "Stack-Single-Cube-From-Drawer": "Open the closed drawer, and stack the cube on the cube in front of the drawer",
  "Stack-Can": "put can on the saucer",
  "Stack-Can-From-Drawer": "Put can on the saucer, and Close the drawer",
  "Stack-Can-Into-Drawer": "Open the drawer, and Put can on the saucer",
  "Open-Laptop": "open the laptop",
}

IMG_MEAN = [0.485, 0.456, 0.406]
MANO_PARAMS_LENGTH = 15

def to_pose(eef):
    eef_pose = np.eye(4)[np.newaxis].repeat(eef.shape[0], axis=0)
    eef_position = eef[:, :3]
    eef_rotation = eef[:, 3:]
    eef_rotation = batched_rpy_to_R(eef_rotation)
    eef_pose[:, :3, 3] = eef_position
    eef_pose[:, :3, :3] = eef_rotation
    return eef_pose
    

mano_per_dim_min = [
  -1,
  1.5,
  -2,
  -3,
  -1.5,
  -1
]
mano_per_dim_min = np.concatenate([
  np.array(mano_per_dim_min),
  -4 * np.ones(9),
])
mano_per_dim_max = [
  2.2,
  3.5,
  1,
  0.5,
  4,
  5
]
mano_per_dim_max = np.concatenate([
  np.array(mano_per_dim_max),
  4 * np.ones(9),
])
mano_range = mano_per_dim_max - mano_per_dim_min

def norm_hand_dof(hand_dof):
  mano_per_dim_min_device = mano_per_dim_min
  mano_range_device = mano_range
  return (hand_dof - mano_per_dim_min_device) / mano_range_device

def get_language_instruction(task):
  task_name = task[9:-3]
  return LANGUAGE_MAPPING[task_name]

def expand2square(pil_img, background_color):
    width, height = pil_img.size
    if width == height:
        return pil_img
    elif width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result
    else:
        result = Image.new(pil_img.mode, (height, height), background_color)
        result.paste(pil_img, ((height - width) // 2, 0))
        return result

def pad_to_length(arr: np.ndarray, target_len: int) -> np.ndarray:
    current_len = arr.shape[0]
    if current_len >= target_len:
        return arr[:target_len]  
    else:
        # 计算需要 padding 的数量
        pad_width = target_len - current_len
        return np.pad(arr, pad_width=((0, pad_width), (0, 0)), mode='edge')



class ModelInterface:
    """Base interface for model inference and data processing"""
    
    @staticmethod
    def encode_image(image: np.ndarray) -> str:
        _, buffer = cv2.imencode('.jpg', image)
        return base64.b64encode(buffer.tobytes()).decode('utf-8')
    
    @staticmethod
    def decode_image(image_data: str) -> np.ndarray:
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    @staticmethod
    def tensor_to_numpy(obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().numpy()
        elif isinstance(obj, np.ndarray):
            return obj
        return np.array(obj)
    
    @classmethod
    def setup(cls, *args, **kwargs):
        """Setup and create model interface instance
        
        This method should be overridden by subclasses to provide
        model-specific initialization logic.
        """
        raise NotImplementedError("Subclasses must implement setup()")
    
    def infer(self, rgb_obs_hist, left_finger_tip, right_finger_tip, 
              left_ee_pose, right_ee_pose, qpos, cam_intrinsics,
              language_instruction=None, task_name=None, 
              input_hand_dof=None, raw_width=1280, raw_height=720):
        """Perform model inference and return formatted response
        
        Args:
            rgb_obs_hist: List of RGB images (numpy arrays)
            left_finger_tip: Left finger tip position
            right_finger_tip: Right finger tip position
            left_ee_pose: Left end-effector pose
            right_ee_pose: Right end-effector pose
            qpos: Joint positions
            cam_intrinsics: Camera intrinsics matrix
            language_instruction: Optional language instruction
            task_name: Optional task name
            input_hand_dof: Optional input hand DOF flag
            raw_width: Image width
            raw_height: Image height
            
        Returns:
            dict: Formatted response with 'action' and 'vis' keys
        """
        raise NotImplementedError("Subclasses must implement infer()")


class EgoVLAInterface(ModelInterface):
    """EgoVLA model inference implementation"""
    
    def __init__(self, model, tokenizer, model_args, data_args, training_args):
        self.model = model.to("cuda")
        self.model.eval()
        self.tokenizer = tokenizer
        self.model_args = model_args
        self.data_args = data_args
        self.training_args = training_args
        self.data_args.sep_query_token = self.model_args.sep_query_token
        self._init_history_buffers()
    
    def _init_history_buffers(self):
        """Initialize history buffers for images"""
        self.rgb_obs_hist = deque(maxlen=120)  # Image history
    
    def reset_history(self, rgb_obs=None):
        """Reset all history buffers and optionally initialize with an observation
        
        Args:
            rgb_obs: Optional initial RGB observation to add to history after reset
        """
        self._init_history_buffers()
        rgb_obs_resized = cv2.resize(rgb_obs, (384, 384))
        self.rgb_obs_hist.append(rgb_obs_resized)
    
    @classmethod
    def setup(cls, model_path, model_args, data_args, training_args):
        """Create and initialize EgoVLAInterface"""
        model_args.model_name_or_path = model_path
        model, tokenizer, model_args, data_args, training_args = load_model_eval(
            model_args, data_args, training_args
        )
        return cls(model, tokenizer, model_args, data_args, training_args)
    
    def infer(self, rgb_obs, left_finger_tip, right_finger_tip, 
              left_ee_pose, right_ee_pose, qpos, cam_intrinsics,
              language_instruction=None, task_name=None, 
              input_hand_dof=None, raw_width=1280, raw_height=720):
        """Perform model inference
        
        Args:
            rgb_obs: Single RGB image (numpy array), will be resized and added to history
            left_finger_tip: Left finger tip position
            right_finger_tip: Right finger tip position
            left_ee_pose: Left end-effector pose
            right_ee_pose: Right end-effector pose
            qpos: Joint positions
            cam_intrinsics: Camera intrinsics matrix
            language_instruction: Optional language instruction
            task_name: Optional task name
            input_hand_dof: Optional input hand DOF flag
            raw_width: Image width
            raw_height: Image height
            
        Returns:
            dict: Formatted response with smoothed 'action' and 'vis' keys
        """
        # Resize and add to image history (before inference)
        rgb_obs_resized = cv2.resize(rgb_obs, (384, 384))
        self.rgb_obs_hist.append(rgb_obs_resized)
        
        # Process proprioceptive input
        input_hand_dof_val = input_hand_dof if input_hand_dof is not None else self.data_args.input_hand_dof
        proprio_input, raw_proprio_inputs = process_proprio_input(
            left_finger_tip, right_finger_tip, left_ee_pose, right_ee_pose,
            qpos, cam_intrinsics, input_hand_dof=input_hand_dof_val
        )
        
        # Get language instruction
        if language_instruction is None:
            if task_name is None:
                raise ValueError("Either language_instruction or task_name must be provided")
            language_instruction = get_language_instruction(task_name)
        
        # Process input
        raw_data_dict = process_input(
            list(self.rgb_obs_hist), proprio_input.to("cuda"), language_instruction,
            self.data_args, self.model_args, self.tokenizer
        )
        raw_data_dict.update(raw_proprio_inputs)
        raw_data_dict["raw_width"] = raw_width
        raw_data_dict["raw_height"] = raw_height

        # Model inference
        with torch.inference_mode():
            left_ee_pose, right_ee_pose, left_mano_hand, right_mano_hand, \
                left_ee_trans_cam, right_ee_trans_cam, pred_3d = model_infer(
                    raw_data_dict, self.model, self.tokenizer
                )
        
        # Convert to numpy
        left_ee_pose = self.tensor_to_numpy(left_ee_pose)
        right_ee_pose = self.tensor_to_numpy(right_ee_pose)
        left_mano_hand = self.tensor_to_numpy(left_mano_hand)
        right_mano_hand = self.tensor_to_numpy(right_mano_hand)
        
        return {
            "action": {
                "left_ee_pose": left_ee_pose.tolist(),
                "right_ee_pose": right_ee_pose.tolist(),
                "left_mano_hand": left_mano_hand.tolist(),
                "right_mano_hand": right_mano_hand.tolist(),
            },
            "vis": {
                "left_ee_trans_cam": self.tensor_to_numpy(left_ee_trans_cam).tolist(),
                "right_ee_trans_cam": self.tensor_to_numpy(right_ee_trans_cam).tolist(),
                "pred_3d": self.tensor_to_numpy(pred_3d).tolist(),
            }
        }

# class WAMInterface(ModelInterface):
#     """WAM inference implementation"""
    
#     def __init__(self, model, cfg, model_args, data_args, training_args):

#         self.cfg = cfg
#         self.model = model.to("cuda")
#         self.model.eval()
        
#         # Load dataset to get processor and transforms
#         dataset = get_vla_dataset(cfg.datasets.vla_data, model_id=cfg.framework.qwenvl.base_vlm)
#         self.dataset = dataset.datasets[0] if hasattr(dataset, 'datasets') else dataset
#         self.transforms = self.dataset.transforms
#         # self.processor = dataset.processor
#         # self.vlm_id = cfg.framework.qwenvl.base_vlm
        
#         # # Get CoT_prompt if available
#         # self.CoT_prompt = getattr(self.dataset, 'CoT_prompt', None)

#         hand_mano_retarget_net = HandActuationNet(
#             input_dim=12 * 2, output_dim=15 * 2
#         ) 
#         hand_mano_retarget_net.load_state_dict(
#             torch.load("/mnt/home/liukai/EgoVLA/hand_mano_retarget_net.pth")
#         )
#         hand_mano_retarget_net.to("cuda")
#         self.hand_mano_retarget_net = hand_mano_retarget_net     
#         self.model_args = model_args
#         self.data_args = data_args
#         self.training_args = training_args
#         self.data_args.sep_query_token = self.model_args.sep_query_token
        
#         self._init_history_buffers()
    
#     def _init_history_buffers(self):
#         """Initialize history buffers for images"""
#         self.rgb_obs_hist = deque(maxlen=120)  # Image history
    
#     def reset_history(self, rgb_obs=None):
#         """Reset all history buffers and optionally initialize with an observation
        
#         Args:
#             rgb_obs: Optional initial RGB observation to add to history after reset
#         """
#         self._init_history_buffers()  
#         rgb_obs_resized = cv2.resize(rgb_obs, (224, 224))
#         self.rgb_obs_hist.append(rgb_obs_resized)
    
#     @classmethod
#     def setup(cls, config_path: str, model_path, model_args, data_args, training_args):
#         """Create and initialize WAMInterface"""
#         cfg = OmegaConf.load(config_path)
#         cfg.evaluation.model_path = model_path
#         model: baseframework = build_framework(cfg)
#         model = model.from_pretrained(pretrained_checkpoint=cfg.evaluation.model_path)
#         return cls(model, cfg, model_args, data_args, training_args)
#     def process_proprio_input(
#         self,
#         left_finger_tip,
#         right_finger_tip,
#         left_ee_pose,
#         right_ee_pose,
#         current_qpos,
#         cam_intrinsics,
#     ):
    
#         left_ee_pose_cam_frame = pose_to_cam_frame(
#             to_pose(left_ee_pose)
#         )
#         right_ee_pose_cam_frame = pose_to_cam_frame(
#             to_pose(right_ee_pose)
#         )
#         # Finger tip pos
#         left_finger_tip_pos_cam_frame = to_cam_frame(
#             left_finger_tip
#         )
#         right_finger_tip_pos_cam_frame = to_cam_frame(
#             right_finger_tip
#         )
#         # align axis to MANO
#         mano_kps3d_right = obtain_mano_pose_otv_inspire_single_step(
#             right_ee_pose_cam_frame, is_right=True
#         )
#         mano_kps3d_left = obtain_mano_pose_otv_inspire_single_step(
#             left_ee_pose_cam_frame, is_right=True
#         )
#         # 3d camera point to 2d image point
#         right_mano_ee_2d = project_points(
#             right_ee_pose_cam_frame[:, :3, -1], cam_intrinsics
#         )

#         left_mano_ee_2d = project_points(
#             left_ee_pose_cam_frame[:, :3, -1], cam_intrinsics
#         )

#         # current qpos to mano param
#         mano_dof = infer_retarget_to_mano(self.hand_mano_retarget_net, current_qpos)
#         mano_dof_left = norm_hand_dof(mano_dof[:15])
#         mano_dof_left = norm_hand_dof(mano_dof_left)
#         mano_dof_right = norm_hand_dof(mano_dof[15:])
#         mano_dof_right = norm_hand_dof(mano_dof_right)

#         current_proprio = {
#             "left_hand_pose": {
#             # "mano_kps3d": mano_kps3d_left["mano_kp_predicted"],
#             # "mano_parameters": mano_kps3d_left["optimized_mano_parameters"],
#             "mano_parameters": mano_dof_left,
#             "mano_rot": mano_kps3d_left["optimized_mano_rot"],
#             "mano_trans": mano_kps3d_left["optimized_mano_trans"],
#             "mano_ee_2d": left_mano_ee_2d,
#             "finger_tip": left_finger_tip_pos_cam_frame
#             }, 
#             "right_hand_pose": {
#             # "mano_kps3d": mano_kps3d_right["mano_kp_predicted"],
#             # "mano_parameters": mano_kps3d_right["optimized_mano_parameters"],
#             "mano_parameters": mano_dof_right,
#             "mano_rot": mano_kps3d_right["optimized_mano_rot"],
#             "mano_trans": mano_kps3d_right["optimized_mano_trans"],
#             "mano_ee_2d": right_mano_ee_2d,
#             "finger_tip": right_finger_tip_pos_cam_frame
#             }
#         }

#         ee_2d_inputs = np.concatenate([
#             current_proprio["left_hand_pose"]["mano_ee_2d"],
#             current_proprio["right_hand_pose"]["mano_ee_2d"]
#         ], axis=-1)

#         ee_3d_inputs = np.concatenate([
#             current_proprio["left_hand_pose"]["mano_trans"],
#             current_proprio["right_hand_pose"]["mano_trans"]
#         ], axis=-1)

#         ee_rot_inputs = np.concatenate([
#             current_proprio["left_hand_pose"]["mano_rot"],
#             current_proprio["right_hand_pose"]["mano_rot"]
#         ], axis=-1)

#         hand_dof_inputs = np.concatenate([
#             current_proprio["left_hand_pose"]["mano_parameters"],
#             current_proprio["right_hand_pose"]["mano_parameters"]
#         ], axis=-1)


#         proprio_input = np.concatenate([
#             ee_2d_inputs.reshape(-1, 4),
#             ee_3d_inputs.reshape(-1, 6),
#             ee_rot_inputs.reshape(-1, 6),
#             hand_dof_inputs.reshape(-1, 30)
#         ], axis=-1)

#         state_dict = {
#             "state.left_mano_ee_2d": proprio_input[:, :2],
#             "state.right_mano_ee_2d": proprio_input[:, 2:4],
#             "state.left_eef_position": proprio_input[:, 4:7],
#             "state.right_eef_position": proprio_input[:, 7:10],
#             "state.left_eef_rotation": proprio_input[:, 10:13],
#             "state.right_eef_rotation": proprio_input[:, 13:16],
#             "state.left_mano_parameters": proprio_input[:, 16:31],
#             "state.right_mano_parameters": proprio_input[:, 31:46],
#         }
        
#         return proprio_input, state_dict
#     def prepare_inputs(
#         self, rgb_obs, language_instruction, task_name,
#         left_finger_tip, right_finger_tip, left_ee_pose, right_ee_pose,
#         current_qpos, cam_intrinsics
#     ):
#         # Process and add image to history
#         # background_color = tuple(int(x*255) for x in IMG_MEAN)
#         image = Image.fromarray(rgb_obs)
#         # image = expand2square(image, background_color)
#         image = image.resize((224, 224))  # resize 224*224 to meet WAM training setup
#         self.rgb_obs_hist.append(np.array(image))
        
#         # Get language instruction
#         if language_instruction is None:
#             if task_name is None:
#                 raise ValueError("Either language_instruction or task_name must be provided")
#             language_instruction = get_language_instruction(task_name)
        
#         # Build data point similar to dataset format
#         # Note: For WAM, we may not have state, so we create a minimal data point
#         data_point = {
#             "image": [image],
#             "lang": language_instruction, 
#             "embodiment_id": 20,
#         }
        
#         # Add state if available in config
#         if hasattr(self.cfg.framework, 'action_model') and self.cfg.framework.action_model.state_dim is not None:
#             _, state_dict = self.process_proprio_input(left_finger_tip, right_finger_tip, left_ee_pose, right_ee_pose, current_qpos, cam_intrinsics)
#             state = self.transforms(state_dict)
#             concat_state = []
#             for key, value in state.items():
#                 concat_state.append(value)
#             data_point["state"] = np.concatenate(concat_state, axis=-1)
        
#         return data_point
        
#     def prepare_inputs_with_vlm_preprocess(
#         self, rgb_obs, language_instruction, task_name,
#         left_finger_tip, right_finger_tip, left_ee_pose, right_ee_pose,
#         current_qpos, cam_intrinsics
#     ):
#         # Process and add image to history
#         # background_color = tuple(int(x*255) for x in IMG_MEAN)
#         image = Image.fromarray(rgb_obs)
#         # image = expand2square(image, background_color)
#         image = image.resize((224, 224))  # resize 224*224 to meet WAM training setup
#         self.rgb_obs_hist.append(np.array(image))
        
#         # Get language instruction
#         if language_instruction is None:
#             if task_name is None:
#                 raise ValueError("Either language_instruction or task_name must be provided")
#             language_instruction = get_language_instruction(task_name)

#         # Build VLM inputs
#         images = [image]
#         if "Qwen2.5" in self.vlm_id:
#             vlm_inputs = build_vlm_inputs(self.processor, images, language_instruction, CoT_prompt=self.CoT_prompt, solution=None)
#         elif "Florence" in self.vlm_id:
#             vlm_inputs = build_florence_inputs(self.processor, images, language_instruction)
#         elif "Qwen3" in self.vlm_id:
#             vlm_inputs = build_Qwen3_inputs(self.processor, images, language_instruction, CoT_prompt=self.CoT_prompt, solution=None)
#         else:
#             raise ValueError(f"Unsupported VLM ID: {self.vlm_id}")
        
#         # Build data point similar to dataset format
#         # Note: For WAM, we may not have state, so we create a minimal data point
#         data_point = {
#             "image": images,
#             "embodiment_id": 20,
#             "vlm_inputs": vlm_inputs,
#         }
        
#         # Add state if available in config
#         if hasattr(self.cfg.framework, 'action_model') and self.cfg.framework.action_model.state_dim is not None:
#             state = self.process_proprio_input(left_finger_tip, right_finger_tip, left_ee_pose, right_ee_pose, current_qpos, cam_intrinsics)
#             data_point['state'] = state
#         # Build batch using appropriate collate_fn
#         if "Qwen3" in self.vlm_id:
#             batch = collate_fn_Qwen3([data_point], self.processor)
#         else:
#             batch = collate_fn([data_point], self.processor)
        
#         # Move batch to cuda
#         for k, v in batch.items():
#             if isinstance(v, torch.Tensor):
#                 batch[k] = v.to("cuda")
#         return batch
#     def action_post_process(self, action_dict, left_ee_pose, right_ee_pose, cam_extrinsics=None):
#         # offset
#         left_wrist_offset = np.linalg.inv(EEF_OFFSET["left_wrist"])
#         right_wrist_offset = np.linalg.inv(EEF_OFFSET["right_wrist"])
#         main_cam_inv = np.linalg.inv(main_cam_transformation)
#         # Unapply transforms
#         unnormalized_actions = self.transforms.unapply(action_dict)
#         # Convert to numpy and format output similar to EgoVLAInterface
#         # Extract first step action for return
#         # left_rot = np.concatenate([
#         #     left_ee_pose[:, 4:],
#         #     left_ee_pose[:, 3:4]
#         # ], axis=1)
#         # # print(rot.shape)
#         # left_rot = R.from_quat(left_rot) 
#         # curr_left_rpy = batched_R_to_rpy(left_rot.as_matrix())
#         # curr_left_ee_pose = np.concatenate([left_ee_pose[:, :3], curr_left_rpy], axis=1)[0]

#         # right_rot = np.concatenate([
#         #     right_ee_pose[:, 4:],
#         #     right_ee_pose[:, 3:4]
#         # ], axis=1)
#         # right_rot = R.from_quat(right_rot)
#         # curr_right_rpy = batched_R_to_rpy(right_rot.as_matrix())
#         # curr_right_ee_pose = np.concatenate([right_ee_pose[:, :3], curr_right_rpy], axis=1)[0]
        
#         # # Try to extract left and right eef poses, predict eef pose is in world frame
#         left_pos = unnormalized_actions["action.left_eef_position"]
#         left_rot = unnormalized_actions["action.left_eef_rotation"]
#         if isinstance(left_pos, torch.Tensor):
#             left_pos = left_pos.cpu().numpy()
#         if isinstance(left_rot, torch.Tensor):
#             left_rot = left_rot.cpu().numpy()
#         left_delta_ee_pose = np.concatenate([left_pos, left_rot], axis=1)
#         left_delta_ee_pose = to_pose(left_delta_ee_pose) # (batch_size, 4, 4)
        
    
#         right_pos = unnormalized_actions["action.right_eef_position"]
#         right_rot = unnormalized_actions["action.right_eef_rotation"]
#         if isinstance(right_pos, torch.Tensor):
#             right_pos = right_pos.cpu().numpy()
#         if isinstance(right_rot, torch.Tensor):
#             right_rot = right_rot.cpu().numpy()
#         right_delta_ee_pose = np.concatenate([right_pos, right_rot], axis=1)
#         right_delta_ee_pose = to_pose(right_delta_ee_pose) # (batch_size, 4, 4)
#         # # delta eef pose to abs eef pose in world frame
#         # pred_left_ee_pose = delta2abs(left_delta_ee_pose, curr_left_ee_pose)[1:]
#         # pred_right_ee_pose = delta2abs(right_delta_ee_pose, curr_right_ee_pose)[1:]
#         pred_left_ee_pose = main_cam_inv @ left_delta_ee_pose @ left_wrist_offset
#         pred_right_ee_pose = main_cam_inv @ right_delta_ee_pose @ right_wrist_offset
#         pred_left_ee_pose = cam_frame_poses_to_world_frame(pred_left_ee_pose)
#         pred_right_ee_pose = cam_frame_poses_to_world_frame(pred_right_ee_pose)
#         # quatenion
#         left_rmatrix = pred_left_ee_pose[:, :3, :3]
#         right_rmatrix = pred_right_ee_pose[:, :3, :3]
#         left_rot_quat = R.from_matrix(left_rmatrix).as_quat()
#         right_rot_quat = R.from_matrix(right_rmatrix).as_quat()
#         left_rot_wxyz = np.concatenate([
#                         left_rot_quat[..., 3:4], left_rot_quat[..., :3],
#                     ], axis=-1)
#         right_rot_wxyz = np.concatenate([
#                         right_rot_quat[..., 3:4], right_rot_quat[..., :3],
#                     ], axis=-1)
#         pred_left_ee_pose = np.concatenate([pred_left_ee_pose[:, :3, 3], left_rot_wxyz], axis=1)
#         pred_right_ee_pose = np.concatenate([pred_right_ee_pose[:, :3, 3], right_rot_wxyz], axis=1)
#         # world frame eef pose to cam frame eef pose
#         if cam_extrinsics is not None:
#             inv_cam_extrinsics = np.linalg.inv(cam_extrinsics)
#             left_ee_in_world = np.eye(4)[np.newaxis].repeat(pred_left_ee_pose.shape[0], axis=0)
#             right_ee_in_world = np.eye(4)[np.newaxis].repeat(pred_right_ee_pose.shape[0], axis=0)
#             left_ee_in_world[:, :3, 3] = pred_left_ee_pose[:, :3]
#             left_ee_in_world[:, :3, :3] = left_rmatrix
#             right_ee_in_world[:, :3, 3] = pred_right_ee_pose[:, :3]
#             right_ee_in_world[:, :3, :3] = right_rmatrix
#             left_eef_in_cam = inv_cam_extrinsics @ left_ee_in_world
#             right_eef_in_cam = inv_cam_extrinsics @ right_ee_in_world
#             left_eef_trans_in_cam = left_eef_in_cam[:, :3, 3]
#             right_eef_trans_in_cam = right_eef_in_cam[:, :3, 3]
#             pred_3d = np.concatenate([left_eef_trans_in_cam, right_eef_trans_in_cam], axis=0).transpose(1, 0, 2)
#         else:
#             left_eef_in_cam = None
#             right_eef_in_cam = None
#             pred_3d = None

#         # mano params
#         left_mano_hand = unnormalized_actions["action.left_mano_hand_param"]
#         right_mano_hand = unnormalized_actions["action.right_mano_hand_param"]
#         mano_dim = left_mano_hand.shape[1]
#         left_mano_hand = np.pad(left_mano_hand, ((0, 0), (0, MANO_PARAMS_LENGTH - mano_dim)), mode="constant")
#         right_mano_hand = np.pad(right_mano_hand, ((0, 0), (0, MANO_PARAMS_LENGTH - mano_dim)), mode="constant")
#         return pred_left_ee_pose, pred_right_ee_pose, left_mano_hand, right_mano_hand, left_eef_in_cam, right_eef_in_cam, pred_3d
    

#     def infer(self, rgb_obs, left_finger_tip, right_finger_tip, 
#               left_ee_pose, right_ee_pose, qpos, cam_intrinsics,
#               language_instruction=None, task_name=None, 
#               input_hand_dof=None, raw_width=1280, raw_height=720, cam_extrinsics=None):
#         """Perform model inference
        
#         Args:
#             rgb_obs: Single RGB image (numpy array), will be resized and added to history
#             left_finger_tip: Left finger tip position
#             right_finger_tip: Right finger tip position
#             left_ee_pose: Left end-effector pose
#             right_ee_pose: Right end-effector pose
#             qpos: Joint positions
#             cam_intrinsics: Camera intrinsics matrix
#             language_instruction: Optional language instruction
#             task_name: Optional task name
#             input_hand_dof: Optional input hand DOF flag
#             raw_width: Image width
#             raw_height: Image height
#             cam_extrinsics: Optional camera extrinsics matrix
            
#         Returns:
#             dict: Formatted response with 'action' and 'vis' keys
#         """
        
#         batch = self.prepare_inputs(
#             rgb_obs, language_instruction, task_name,
#             left_finger_tip, right_finger_tip, left_ee_pose, right_ee_pose,
#             qpos, cam_intrinsics
#         )
        
#         # Model inference
#         action_output = self.model.predict_action(batch)
        
#         # Extract normalized actions
#         normalized_actions = torch.from_numpy(action_output["normalized_actions"][0])  # (action_horizon, action_dim)
        
#         # Get action keys from config
#         modality_keys = [
#             "action.left_eef_position",
#             "action.left_eef_rotation",
#             "action.right_eef_position",
#             "action.right_eef_rotation",
#             "action.left_mano_hand_param",
#             "action.right_mano_hand_param",
#             ]
        
#         # Unapply transforms to get unnormalized actions
#         # Build action dict for unapply
#         action_dict = {}
#         action_idx = 0
#         for key in modality_keys:
#             if key.startswith("action."):
#                 subkey = key.replace("action.", "")
#                 # Get dimension from metadata
#                 # if subkey in self.dataset.metadata.modalities.action.keys():
#                 #     action_dim = self.dataset.metadata.modalities.action[subkey].shape[0]
#                 # else:
#                 # Fallback: assume common dimensions
#                 if "position" in subkey:
#                     action_dim = 3
#                 elif "rotation" in subkey:
#                     action_dim = 3  # or 6 for 6D rotation
#                 elif "gripper" in subkey:
#                     action_dim = 1
#                 elif "mano_hand_param" in subkey:
#                     action_dim = 6
#                 else:
#                     action_dim = 1
#                 # import pdb; pdb.set_trace()
#                 action_dict[key] = normalized_actions[:, action_idx:action_idx+action_dim]
#                 action_idx += action_dim
#         pred_left_ee_pose, pred_right_ee_pose, left_mano_hand, right_mano_hand, \
#             left_eef_in_cam, right_eef_in_cam, pred_3d = self.action_post_process(action_dict, left_ee_pose, right_ee_pose, cam_extrinsics)
        
#         # Convert to numpy
#         pred_left_ee_pose = self.tensor_to_numpy(pred_left_ee_pose)
#         pred_right_ee_pose = self.tensor_to_numpy(pred_right_ee_pose)
#         left_mano_hand = self.tensor_to_numpy(left_mano_hand)
#         right_mano_hand = self.tensor_to_numpy(right_mano_hand)
        
#         return {
#             "action": {
#                 "left_ee_pose": pred_left_ee_pose.tolist(),
#                 "right_ee_pose": pred_right_ee_pose.tolist(),
#                 "left_mano_hand": left_mano_hand.tolist(),
#                 "right_mano_hand": right_mano_hand.tolist(),
#             },
#             "vis": {
#                 "left_ee_trans_cam": self.tensor_to_numpy(left_eef_in_cam).tolist() if left_eef_in_cam is not None else None,
#                 "right_ee_trans_cam": self.tensor_to_numpy(right_eef_in_cam).tolist() if right_eef_in_cam is not None else None,
#                 "pred_3d": self.tensor_to_numpy(pred_3d).tolist() if pred_3d is not None else None,
#             }
#         }


class WAMInterface(ModelInterface):
    """WAM inference implementation"""
    
    def __init__(self, model, cfg, stats_path, model_args, data_args, training_args):

        self.cfg = cfg
        self.model = model.to("cuda")
        self.model.eval()
        
        # Load dataset to get processor and transforms

        hand_mano_retarget_net = HandActuationNet(
            input_dim=12 * 2, output_dim=15 * 2
        ) 
        hand_mano_retarget_net.load_state_dict(
            torch.load("/mnt/home/liukai/EgoVLA/hand_mano_retarget_net.pth")
        )
        hand_mano_retarget_net.to("cuda")
        self.hand_mano_retarget_net = hand_mano_retarget_net     
        self.model_args = model_args
        self.data_args = data_args
        self.training_args = training_args
        self.data_args.sep_query_token = self.model_args.sep_query_token
        
        with open(stats_path, "r") as f:
            stats = json.load(f)
        self.state_stats = stats["egovla"]["state"]
        self.action_stats = stats["egovla"]["action"]

        self._init_history_buffers()
    
    def _init_history_buffers(self):
        """Initialize history buffers for images"""
        self.rgb_obs_hist = deque(maxlen=120)  # Image history
    
    def reset_history(self, rgb_obs=None):
        """Reset all history buffers and optionally initialize with an observation
        
        Args:
            rgb_obs: Optional initial RGB observation to add to history after reset
        """
        self._init_history_buffers()  
        rgb_obs_resized = cv2.resize(rgb_obs, (224, 224))
        self.rgb_obs_hist.append(rgb_obs_resized)
    
    @classmethod
    def setup(cls, config_path: str, model_path, model_args, data_args, training_args):
        """Create and initialize WAMInterface"""
        stats_path = config_path.replace('config.yaml', 'dataset_statistics.json')
        
        cfg = OmegaConf.load(config_path)
        model = baseframework.from_pretrained(pretrained_checkpoint=model_path)
        return cls(model, cfg, stats_path, model_args, data_args, training_args)
    def process_proprio_input(
        self,
        left_finger_tip,
        right_finger_tip,
        left_ee_pose,
        right_ee_pose,
        current_qpos,
        cam_intrinsics,
    ):
    
        left_ee_pose_cam_frame = pose_to_cam_frame(
            to_pose(left_ee_pose)
        )
        right_ee_pose_cam_frame = pose_to_cam_frame(
            to_pose(right_ee_pose)
        )
        # Finger tip pos
        left_finger_tip_pos_cam_frame = to_cam_frame(
            left_finger_tip
        )
        right_finger_tip_pos_cam_frame = to_cam_frame(
            right_finger_tip
        )
        # align axis to MANO
        mano_kps3d_right = obtain_mano_pose_otv_inspire_single_step(
            right_ee_pose_cam_frame, is_right=True
        )
        mano_kps3d_left = obtain_mano_pose_otv_inspire_single_step(
            left_ee_pose_cam_frame, is_right=False
        )
        # 3d camera point to 2d image point
        right_mano_ee_2d = project_points(
            right_ee_pose_cam_frame[:, :3, -1], cam_intrinsics
        )

        left_mano_ee_2d = project_points(
            left_ee_pose_cam_frame[:, :3, -1], cam_intrinsics
        )

        # current qpos to mano param
        mano_dof = infer_retarget_to_mano(self.hand_mano_retarget_net, current_qpos)
        mano_dof_left = norm_hand_dof(mano_dof[:15])
        mano_dof_left = norm_hand_dof(mano_dof_left)
        mano_dof_right = norm_hand_dof(mano_dof[15:])
        mano_dof_right = norm_hand_dof(mano_dof_right)

        current_proprio = {
            "left_hand_pose": {
            # "mano_kps3d": mano_kps3d_left["mano_kp_predicted"],
            # "mano_parameters": mano_kps3d_left["optimized_mano_parameters"],
            "mano_parameters": mano_dof_left,
            "mano_rot": mano_kps3d_left["optimized_mano_rot"],
            "mano_trans": mano_kps3d_left["optimized_mano_trans"],
            "mano_ee_2d": left_mano_ee_2d,
            "finger_tip": left_finger_tip_pos_cam_frame
            }, 
            "right_hand_pose": {
            # "mano_kps3d": mano_kps3d_right["mano_kp_predicted"],
            # "mano_parameters": mano_kps3d_right["optimized_mano_parameters"],
            "mano_parameters": mano_dof_right,
            "mano_rot": mano_kps3d_right["optimized_mano_rot"],
            "mano_trans": mano_kps3d_right["optimized_mano_trans"],
            "mano_ee_2d": right_mano_ee_2d,
            "finger_tip": right_finger_tip_pos_cam_frame
            }
        }

        ee_2d_inputs = np.concatenate([
            current_proprio["left_hand_pose"]["mano_ee_2d"],
            current_proprio["right_hand_pose"]["mano_ee_2d"]
        ], axis=-1)

        ee_3d_inputs = np.concatenate([
            current_proprio["left_hand_pose"]["mano_trans"],
            current_proprio["right_hand_pose"]["mano_trans"]
        ], axis=-1)

        ee_rot_inputs = np.concatenate([
            current_proprio["left_hand_pose"]["mano_rot"],
            current_proprio["right_hand_pose"]["mano_rot"]
        ], axis=-1)

        hand_dof_inputs = np.concatenate([
            current_proprio["left_hand_pose"]["mano_parameters"],
            current_proprio["right_hand_pose"]["mano_parameters"]
        ], axis=-1)


        proprio_input = np.concatenate([
            ee_2d_inputs.reshape(-1, 4),
            ee_3d_inputs.reshape(-1, 6),
            ee_rot_inputs.reshape(-1, 6),
            hand_dof_inputs.reshape(-1, 30)
        ], axis=-1)

        state_dict = {
            "state.left_mano_ee_2d": proprio_input[:, :2],
            "state.right_mano_ee_2d": proprio_input[:, 2:4],
            "state.left_eef_position": proprio_input[:, 4:7],
            "state.right_eef_position": proprio_input[:, 7:10],
            "state.left_eef_rotation": proprio_input[:, 10:13],
            "state.right_eef_rotation": proprio_input[:, 13:16],
            "state.left_mano_parameters": proprio_input[:, 16:31],
            "state.right_mano_parameters": proprio_input[:, 31:46],
        }
        
        return proprio_input, state_dict
    def prepare_inputs(
        self, rgb_obs, language_instruction, task_name,
        left_finger_tip, right_finger_tip, left_ee_pose, right_ee_pose,
        current_qpos, cam_intrinsics
    ):
        # Process and add image to history
        background_color = tuple(int(x*255) for x in IMG_MEAN)
        image = Image.fromarray(rgb_obs)
        image = expand2square(image, background_color)
        image = image.resize((224, 224))  # resize 224*224 to meet WAM training setup
        self.rgb_obs_hist.append(np.array(image))
        
        # Get language instruction
        if language_instruction is None:
            if task_name is None:
                raise ValueError("Either language_instruction or task_name must be provided")
            language_instruction = get_language_instruction(task_name)
        
        # Build data point similar to dataset format
        # Note: For WAM, we may not have state, so we create a minimal data point
        data_point = {
            "image": [image],
            "lang": language_instruction, 
            "embodiment_id": 29,
        }
        
        # Add state if available in config
        if hasattr(self.cfg.framework, 'action_model') and self.cfg.framework.action_model.state_dim is not None:
            _, state_dict = self.process_proprio_input(left_finger_tip, right_finger_tip, left_ee_pose, right_ee_pose, current_qpos, cam_intrinsics)
            concat_state = []
            for key, value in state_dict.items():
                concat_state.append(value)
            data_point["state"] = np.concatenate(concat_state, axis=-1)
            data_point["state"] = normalize_states(data_point["state"], self.state_stats)
        return data_point
        
    def action_post_process(self, action: np.ndarray, cam_extrinsics=None):
        # offset
        left_wrist_offset = np.linalg.inv(EEF_OFFSET["left_wrist"])
        right_wrist_offset = np.linalg.inv(EEF_OFFSET["right_wrist"])
        main_cam_inv = np.linalg.inv(main_cam_transformation)
        # Unapply transforms
        unnormalized_actions = unnormalize_actions(action, self.action_stats)
        # Convert to numpy and format output similar to EgoVLAInterface
        # Extract first step action for return
        # left_rot = np.concatenate([
        #     left_ee_pose[:, 4:],
        #     left_ee_pose[:, 3:4]
        # ], axis=1)
        # # print(rot.shape)
        # left_rot = R.from_quat(left_rot) 
        # curr_left_rpy = batched_R_to_rpy(left_rot.as_matrix())
        # curr_left_ee_pose = np.concatenate([left_ee_pose[:, :3], curr_left_rpy], axis=1)[0]

        # right_rot = np.concatenate([
        #     right_ee_pose[:, 4:],
        #     right_ee_pose[:, 3:4]
        # ], axis=1)
        # right_rot = R.from_quat(right_rot)
        # curr_right_rpy = batched_R_to_rpy(right_rot.as_matrix())
        # curr_right_ee_pose = np.concatenate([right_ee_pose[:, :3], curr_right_rpy], axis=1)[0]
        
        # # Try to extract left and right eef poses, predict eef pose is in world frame
        left_pos = unnormalized_actions[:,:3]
        left_rot = unnormalized_actions[:,3:6]
        if isinstance(left_pos, torch.Tensor):
            left_pos = left_pos.cpu().numpy()
        if isinstance(left_rot, torch.Tensor):
            left_rot = left_rot.cpu().numpy()
        left_delta_ee_pose = np.concatenate([left_pos, left_rot], axis=1)
        left_delta_ee_pose = to_pose(left_delta_ee_pose) # (batch_size, 4, 4)
        
    
        right_pos = unnormalized_actions[:,6:9]
        right_rot = unnormalized_actions[:,9:12]
        if isinstance(right_pos, torch.Tensor):
            right_pos = right_pos.cpu().numpy()
        if isinstance(right_rot, torch.Tensor):
            right_rot = right_rot.cpu().numpy()
        right_delta_ee_pose = np.concatenate([right_pos, right_rot], axis=1)
        right_delta_ee_pose = to_pose(right_delta_ee_pose) # (batch_size, 4, 4)
        # # delta eef pose to abs eef pose in world frame
        # pred_left_ee_pose = delta2abs(left_delta_ee_pose, curr_left_ee_pose)[1:]
        # pred_right_ee_pose = delta2abs(right_delta_ee_pose, curr_right_ee_pose)[1:]
        pred_left_ee_pose = main_cam_inv @ left_delta_ee_pose @ left_wrist_offset
        pred_right_ee_pose = main_cam_inv @ right_delta_ee_pose @ right_wrist_offset
        pred_left_ee_pose = cam_frame_poses_to_world_frame(pred_left_ee_pose)
        pred_right_ee_pose = cam_frame_poses_to_world_frame(pred_right_ee_pose)
        # quatenion
        left_rmatrix = pred_left_ee_pose[:, :3, :3]
        right_rmatrix = pred_right_ee_pose[:, :3, :3]
        left_rot_quat = R.from_matrix(left_rmatrix).as_quat()
        right_rot_quat = R.from_matrix(right_rmatrix).as_quat()
        left_rot_wxyz = np.concatenate([
                        left_rot_quat[..., 3:4], left_rot_quat[..., :3],
                    ], axis=-1)
        right_rot_wxyz = np.concatenate([
                        right_rot_quat[..., 3:4], right_rot_quat[..., :3],
                    ], axis=-1)
        pred_left_ee_pose = np.concatenate([pred_left_ee_pose[:, :3, 3], left_rot_wxyz], axis=1)
        pred_right_ee_pose = np.concatenate([pred_right_ee_pose[:, :3, 3], right_rot_wxyz], axis=1)
        # world frame eef pose to cam frame eef pose
        if cam_extrinsics is not None:
            inv_cam_extrinsics = np.linalg.inv(cam_extrinsics)
            left_ee_in_world = np.eye(4)[np.newaxis].repeat(pred_left_ee_pose.shape[0], axis=0)
            right_ee_in_world = np.eye(4)[np.newaxis].repeat(pred_right_ee_pose.shape[0], axis=0)
            left_ee_in_world[:, :3, 3] = pred_left_ee_pose[:, :3]
            left_ee_in_world[:, :3, :3] = left_rmatrix
            right_ee_in_world[:, :3, 3] = pred_right_ee_pose[:, :3]
            right_ee_in_world[:, :3, :3] = right_rmatrix
            left_eef_in_cam = inv_cam_extrinsics @ left_ee_in_world
            right_eef_in_cam = inv_cam_extrinsics @ right_ee_in_world
            left_eef_trans_in_cam = left_eef_in_cam[:, :3, 3]
            right_eef_trans_in_cam = right_eef_in_cam[:, :3, 3]
            pred_3d = np.concatenate([left_eef_trans_in_cam, right_eef_trans_in_cam], axis=0).transpose(1, 0, 2)
        else:
            left_eef_in_cam = None
            right_eef_in_cam = None
            pred_3d = None

        # mano params
        left_mano_hand = unnormalized_actions[:,12:18]
        right_mano_hand = unnormalized_actions[:,18:24]
        mano_dim = left_mano_hand.shape[1]
        left_mano_hand = np.pad(left_mano_hand, ((0, 0), (0, MANO_PARAMS_LENGTH - mano_dim)), mode="constant")
        right_mano_hand = np.pad(right_mano_hand, ((0, 0), (0, MANO_PARAMS_LENGTH - mano_dim)), mode="constant")
        return pred_left_ee_pose, pred_right_ee_pose, left_mano_hand, right_mano_hand, left_eef_in_cam, right_eef_in_cam, pred_3d
    
    def infer(self, rgb_obs, left_finger_tip, right_finger_tip, 
              left_ee_pose, right_ee_pose, qpos, cam_intrinsics,
              language_instruction=None, task_name=None, 
              input_hand_dof=None, raw_width=1280, raw_height=720, cam_extrinsics=None):
        """Perform model inference
        
        Args:
            rgb_obs: Single RGB image (numpy array), will be resized and added to history
            left_finger_tip: Left finger tip position
            right_finger_tip: Right finger tip position
            left_ee_pose: Left end-effector pose
            right_ee_pose: Right end-effector pose
            qpos: Joint positions
            cam_intrinsics: Camera intrinsics matrix
            language_instruction: Optional language instruction
            task_name: Optional task name
            input_hand_dof: Optional input hand DOF flag
            raw_width: Image width
            raw_height: Image height
            cam_extrinsics: Optional camera extrinsics matrix
            
        Returns:
            dict: Formatted response with 'action' and 'vis' keys
        """
        
        batch = self.prepare_inputs(
            rgb_obs, language_instruction, task_name,
            left_finger_tip, right_finger_tip, left_ee_pose, right_ee_pose,
            qpos, cam_intrinsics
        )
        
        # Model inference
        action_output = self.model.predict_action(batch)
        
        # Extract normalized actions
        normalized_actions = torch.from_numpy(action_output["normalized_actions"][0])  # (action_horizon, action_dim)
        
        pred_left_ee_pose, pred_right_ee_pose, left_mano_hand, right_mano_hand, \
            left_eef_in_cam, right_eef_in_cam, pred_3d = self.action_post_process(normalized_actions, cam_extrinsics)
        
        # Convert to numpy
        pred_left_ee_pose = self.tensor_to_numpy(pred_left_ee_pose)
        pred_right_ee_pose = self.tensor_to_numpy(pred_right_ee_pose)
        left_mano_hand = self.tensor_to_numpy(left_mano_hand)
        right_mano_hand = self.tensor_to_numpy(right_mano_hand)
        
        return {
            "action": {
                "left_ee_pose": pred_left_ee_pose.tolist(),
                "right_ee_pose": pred_right_ee_pose.tolist(),
                "left_mano_hand": left_mano_hand.tolist(),
                "right_mano_hand": right_mano_hand.tolist(),
            },
            "vis": {
                "left_ee_trans_cam": self.tensor_to_numpy(left_eef_in_cam).tolist() if left_eef_in_cam is not None else None,
                "right_ee_trans_cam": self.tensor_to_numpy(right_eef_in_cam).tolist() if right_eef_in_cam is not None else None,
                "pred_3d": self.tensor_to_numpy(pred_3d).tolist() if pred_3d is not None else None,
            }
        }

class WAMKPInterface(ModelInterface):
    """WAM mano keypoint inference implementation"""
    
    def __init__(self, model, cfg, model_args, data_args, training_args):

        self.cfg = cfg
        self.model = model.to("cuda")
        self.model.eval()
        
        # Load dataset to get processor and transforms
        dataset = get_vla_dataset(cfg.datasets.vla_data, model_id=cfg.framework.qwenvl.base_vlm)
        self.dataset = dataset.datasets[0] if hasattr(dataset, 'datasets') else dataset
        self.transforms = self.dataset.transforms
        self.processor = dataset.processor
        self.vlm_id = cfg.framework.qwenvl.base_vlm
        
        # Get CoT_prompt if available
        self.CoT_prompt = getattr(self.dataset, 'CoT_prompt', None)

        self.hand_actuation_net = HandActuationNet(
            input_dim=30, output_dim=12 * 2
        ) 
        self.hand_actuation_net.load_state_dict(
            torch.load("hand_actuation_net.pth")
        )
        self.hand_actuation_net.to("cuda")
        
        self.model_args = model_args
        self.data_args = data_args
        self.training_args = training_args
        self.data_args.sep_query_token = self.model_args.sep_query_token
        
        self._init_history_buffers()
    
    def _init_history_buffers(self):
        """Initialize history buffers for images"""
        self.rgb_obs_hist = deque(maxlen=120)  # Image history
    
    def reset_history(self, rgb_obs=None):
        """Reset all history buffers and optionally initialize with an observation
        
        Args:
            rgb_obs: Optional initial RGB observation to add to history after reset
        """
        self._init_history_buffers()  
        rgb_obs_resized = cv2.resize(rgb_obs, (224, 224))
        self.rgb_obs_hist.append(rgb_obs_resized)
    
    @classmethod
    def setup(cls, config_path: str, model_path, model_args, data_args, training_args):
        """Create and initialize WAMInterface"""
        cfg = OmegaConf.load(config_path)
        cfg.evaluation.model_path = model_path
        model: baseframework = build_framework(cfg)
        model = model.from_pretrained(pretrained_checkpoint=cfg.evaluation.model_path)
        return cls(model, cfg, model_args, data_args, training_args)
    
    def prepare_inputs(self, rgb_obs, language_instruction, task_name):
        # Process and add image to history
        background_color = tuple(int(x*255) for x in IMG_MEAN)
        image = Image.fromarray(rgb_obs)
        image = expand2square(image, background_color)
        image = image.resize((224, 224))  # resize 224*224 to meet WAM training setup
        self.rgb_obs_hist.append(np.array(image))
        
        # Get language instruction
        if language_instruction is None:
            if task_name is None:
                raise ValueError("Either language_instruction or task_name must be provided")
            language_instruction = get_language_instruction(task_name)

        # Build VLM inputs
        images = [image]
        if "Qwen2.5" in self.vlm_id:
            vlm_inputs = build_vlm_inputs(self.processor, images, language_instruction, CoT_prompt=self.CoT_prompt, solution=None)
        elif "Florence" in self.vlm_id:
            vlm_inputs = build_florence_inputs(self.processor, images, language_instruction)
        elif "Qwen3" in self.vlm_id:
            vlm_inputs = build_Qwen3_inputs(self.processor, images, language_instruction, CoT_prompt=self.CoT_prompt, solution=None)
        else:
            raise ValueError(f"Unsupported VLM ID: {self.vlm_id}")
        
        # Build data point similar to dataset format
        # Note: For WAM, we may not have state, so we create a minimal data point
        data_point = {
            "image": images,
            "embodiment_id": 20,
            "vlm_inputs": vlm_inputs,
        }
        
        # Add state if available in config
        if hasattr(self.cfg.framework, 'action_model') and self.cfg.framework.action_model.state_dim is not None:
            # Create dummy state if needed (you may need to construct actual state from inputs)
            state_dim = self.cfg.framework.action_model.state_dim
            # For now, create zeros - you may need to construct actual state from left_ee_pose, right_ee_pose, etc.
            state = np.zeros((1, state_dim), dtype=np.float32)
            data_point["state"] = state
        # Build batch using appropriate collate_fn
        if "Qwen3" in self.vlm_id:
            batch = collate_fn_Qwen3([data_point], self.processor)
        else:
            batch = collate_fn([data_point], self.processor)
        
        # Move batch to cuda
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to("cuda")
        return batch

    def action_post_process(self, action_dict, left_ee_pose, right_ee_pose, cam_extrinsics=None):
        # offset
        left_wrist_offset = np.linalg.inv(EEF_OFFSET["left_wrist"])
        right_wrist_offset = np.linalg.inv(EEF_OFFSET["right_wrist"])
        main_cam_inv = np.linalg.inv(main_cam_transformation)

        # Unapply transforms
        unnormalized_actions = self.transforms.unapply(action_dict)
        # Convert to numpy and format output similar to EgoVLAInterface
        # Extract first step action for return
        left_rot = np.concatenate([
            left_ee_pose[:, 4:],
            left_ee_pose[:, 3:4]
        ], axis=1)
        # print(rot.shape)
        left_rot = R.from_quat(left_rot) 
        curr_left_rpy = batched_R_to_rpy(left_rot.as_matrix())
        curr_left_ee_pose = np.concatenate([left_ee_pose[:, :3], curr_left_rpy], axis=1)[0]

        right_rot = np.concatenate([
            right_ee_pose[:, 4:],
            right_ee_pose[:, 3:4]
        ], axis=1)
        right_rot = R.from_quat(right_rot)
        curr_right_rpy = batched_R_to_rpy(right_rot.as_matrix())
        curr_right_ee_pose = np.concatenate([right_ee_pose[:, :3], curr_right_rpy], axis=1)[0]
        
        # # Try to extract left and right eef poses, predict eef pose is in world frame
        left_pos = unnormalized_actions["action.left_eef_position"]
        left_rot = unnormalized_actions["action.left_eef_rotation"]
        if isinstance(left_pos, torch.Tensor):
            left_pos = left_pos.cpu().numpy()
        if isinstance(left_rot, torch.Tensor):
            left_rot = left_rot.cpu().numpy()
        left_delta_ee_pose = np.concatenate([left_pos, left_rot], axis=1)
        left_delta_ee_pose = to_pose(left_delta_ee_pose) # (batch_size, 4, 4)
        
    
        right_pos = unnormalized_actions["action.right_eef_position"]
        right_rot = unnormalized_actions["action.right_eef_rotation"]
        if isinstance(right_pos, torch.Tensor):
            right_pos = right_pos.cpu().numpy()
        if isinstance(right_rot, torch.Tensor):
            right_rot = right_rot.cpu().numpy()
        right_delta_ee_pose = np.concatenate([right_pos, right_rot], axis=1)
        right_delta_ee_pose = to_pose(right_delta_ee_pose) # (batch_size, 4, 4)
        # # delta eef pose to abs eef pose in world frame
        pred_left_ee_pose = delta2abs(left_delta_ee_pose, curr_left_ee_pose)[1:]
        pred_right_ee_pose = delta2abs(right_delta_ee_pose, curr_right_ee_pose)[1:]
        pred_left_ee_pose = main_cam_inv @ left_delta_ee_pose @ left_wrist_offset
        pred_right_ee_pose = main_cam_inv @ right_delta_ee_pose @ right_wrist_offset
        pred_left_ee_pose = cam_frame_poses_to_world_frame(pred_left_ee_pose)
        pred_right_ee_pose = cam_frame_poses_to_world_frame(pred_right_ee_pose)
        # quatenion
        left_rmatrix = pred_left_ee_pose[:, :3, :3]
        right_rmatrix = pred_right_ee_pose[:, :3, :3]
        left_rot_quat = R.from_matrix(left_rmatrix).as_quat()
        right_rot_quat = R.from_matrix(right_rmatrix).as_quat()
        left_rot_wxyz = np.concatenate([
                        left_rot_quat[..., 3:4], left_rot_quat[..., :3],
                    ], axis=-1)
        right_rot_wxyz = np.concatenate([
                        right_rot_quat[..., 3:4], right_rot_quat[..., :3],
                    ], axis=-1)
        pred_left_ee_pose = np.concatenate([pred_left_ee_pose[:, :3, 3], left_rot_wxyz], axis=1)
        pred_right_ee_pose = np.concatenate([pred_right_ee_pose[:, :3, 3], right_rot_wxyz], axis=1)
        # world frame eef pose to cam frame eef pose
        if cam_extrinsics is not None:
            inv_cam_extrinsics = np.linalg.inv(cam_extrinsics)
            left_ee_in_world = np.eye(4)[np.newaxis].repeat(pred_left_ee_pose.shape[0], axis=0)
            right_ee_in_world = np.eye(4)[np.newaxis].repeat(pred_right_ee_pose.shape[0], axis=0)
            left_ee_in_world[:, :3, 3] = pred_left_ee_pose[:, :3]
            left_ee_in_world[:, :3, :3] = left_rmatrix
            right_ee_in_world[:, :3, 3] = pred_right_ee_pose[:, :3]
            right_ee_in_world[:, :3, :3] = right_rmatrix
            left_eef_in_cam = inv_cam_extrinsics @ left_ee_in_world
            right_eef_in_cam = inv_cam_extrinsics @ right_ee_in_world
            left_eef_trans_in_cam = left_eef_in_cam[:, :3, 3]
            right_eef_trans_in_cam = right_eef_in_cam[:, :3, 3]
            pred_3d = np.concatenate([left_eef_trans_in_cam, right_eef_trans_in_cam], axis=0).transpose(1, 0, 2)
        else:
            left_eef_in_cam = None
            right_eef_in_cam = None
            pred_3d = None

        # mano params
        left_mano_hand = unnormalized_actions["action.left_mano_hand"]
        right_mano_hand = unnormalized_actions["action.right_mano_hand"]
        return pred_left_ee_pose, pred_right_ee_pose, left_mano_hand, right_mano_hand, left_eef_in_cam, right_eef_in_cam, pred_3d
    
    def infer(self, rgb_obs, left_finger_tip, right_finger_tip, 
              left_ee_pose, right_ee_pose, qpos, cam_intrinsics,
              language_instruction=None, task_name=None, 
              input_hand_dof=None, raw_width=1280, raw_height=720, cam_extrinsics=None):
        """Perform model inference
        
        Args:
            rgb_obs: Single RGB image (numpy      array), will be resized and added to history
            left_finger_tip: Left finger tip position
            right_finger_tip: Right finger tip position
            left_ee_pose: Left end-effector pose
            right_ee_pose: Right end-effector pose
            qpos: Joint positions
            cam_intrinsics: Camera intrinsics matrix
            language_instruction: Optional language instruction
            task_name: Optional task name
            input_hand_dof: Optional input hand DOF flag
            raw_width: Image width
            raw_height: Image height
            cam_extrinsics: Optional camera extrinsics matrix
            
        Returns:
            dict: Formatted response with 'action' and 'vis' keys
        """
        
        batch = self.prepare_inputs(rgb_obs, language_instruction, task_name)
        
        # Model inference
        action_output = self.model.predict_action(batch)
        
        # Extract normalized actions
        normalized_actions = torch.from_numpy(action_output["normalized_actions"][0])  # (action_horizon, action_dim)
        
        # Get action keys from config
        modality_keys = [
            "action.left_eef_position",
            "action.left_eef_rotation",
            "action.right_eef_position",
            "action.right_eef_rotation",
            "action.left_mano_hand_param",
            "action.right_mano_hand_param",
            ]
        
        # Unapply transforms to get unnormalized actions
        # Build action dict for unapply
        action_dict = {}
        action_idx = 0
        for key in modality_keys:
            if key.startswith("action."):
                subkey = key.replace("action.", "")
                # Get dimension from metadata
                # if subkey in self.dataset.metadata.modalities.action.keys():
                #     action_dim = self.dataset.metadata.modalities.action[subkey].shape[0]
                # else:
                # Fallback: assume common dimensions
                if "position" in subkey:
                    action_dim = 3
                elif "rotation" in subkey:
                    action_dim = 3  # or 6 for 6D rotation
                elif "gripper" in subkey:
                    action_dim = 1
                elif "mano_hand" in subkey:
                    action_dim = 63
                else:
                    action_dim = 1
                # import pdb; pdb.set_trace()
                action_dict[key] = normalized_actions[:, action_idx:action_idx+action_dim]
                action_idx += action_dim
        pred_left_ee_pose, pred_right_ee_pose, left_mano_hand, right_mano_hand, \
            left_eef_in_cam, right_eef_in_cam, pred_3d = self.action_post_process(action_dict, left_ee_pose, right_ee_pose, cam_extrinsics)
        
        left_qpos, right_qpos = obtain_qpos_from_mano_keypoints(pred_left_ee_pose, pred_right_ee_pose, left_mano_hand, right_mano_hand, self.hand_actuation_net)

        # Convert to numpy
        pred_left_ee_pose = self.tensor_to_numpy(pred_left_ee_pose)
        pred_right_ee_pose = self.tensor_to_numpy(pred_right_ee_pose)
        left_mano_hand = self.tensor_to_numpy(left_mano_hand)
        right_mano_hand = self.tensor_to_numpy(right_mano_hand)
        
        return {
            "action": {
                "left_ee_pose": pred_left_ee_pose.tolist(),
                "right_ee_pose": pred_right_ee_pose.tolist(),
                "left_qpos": left_qpos.tolist(),
                "right_qpos": right_qpos.tolist(),
            },
            "vis": {
                "left_ee_trans_cam": self.tensor_to_numpy(left_eef_in_cam).tolist() if left_eef_in_cam is not None else None,
                "right_ee_trans_cam": self.tensor_to_numpy(right_eef_in_cam).tolist() if right_eef_in_cam is not None else None,
                "pred_3d": self.tensor_to_numpy(pred_3d).tolist() if pred_3d is not None else None,
            }
        }

class REPLAYInterface(ModelInterface):
    """REPLAY inference implementation"""
    
    def __init__(self, action):

        self.actions = action
        self.action_index = 0
        
        self._init_history_buffers()
    
    def _init_history_buffers(self):
        """Initialize history buffers for images"""
        self.rgb_obs_hist = deque(maxlen=120)  # Image history
        self.action_index = 0
    
    def reset_history(self, rgb_obs=None):
        """Reset all history buffers and optionally initialize with an observation
        
        Args:
            rgb_obs: Optional initial RGB observation to add to history after reset
        """
        self._init_history_buffers()  
        rgb_obs_resized = cv2.resize(rgb_obs, (224, 224))
        self.rgb_obs_hist.append(rgb_obs_resized)
    
    @classmethod
    def setup(cls, data_path):
        """Create and initialize REPLAYInterface"""
        data = pd.read_parquet(data_path)
        left_eef = pad_to_length(np.stack(data["eef.left.wrist"]), 400)
        right_eef = pad_to_length(np.stack(data["eef.right.wrist"]), 400)
        left_mano_hand = pad_to_length(np.stack(data["current_left_mano_parameters"])[:, :6], 400)
        right_mano_hand = pad_to_length(np.stack(data["current_right_mano_parameters"])[:, :6], 400)
        # actions = {
        #     "action.left_eef_position": left_eef[:, :3],
        #     "action.left_eef_rotation": left_eef[:, 3:],
        #     "action.right_eef_position": right_eef[:, :3],
        #     "action.right_eef_rotation": right_eef[:, 3:],
        #     "action.left_mano_hand_param": left_mano_hand,
        #     "action.right_mano_hand_param": right_mano_hand,
        # }
        actions = np.concatenate((left_eef, right_eef, left_mano_hand, right_mano_hand), axis=1)
        return cls(actions)

    def action_post_process(self, action_dict, left_ee_pose, right_ee_pose, cam_extrinsics=None):
        # offset
        left_wrist_offset = np.linalg.inv(EEF_OFFSET["left_wrist"])
        right_wrist_offset = np.linalg.inv(EEF_OFFSET["right_wrist"])
        main_cam_inv = np.linalg.inv(main_cam_transformation)

        # Unapply transforms
        unnormalized_actions = action_dict
        # Convert to numpy and format output similar to EgoVLAInterface
        # Extract first step action for return
        # left_rot = np.concatenate([
        #     left_ee_pose[:, 4:],
        #     left_ee_pose[:, 3:4]
        # ], axis=1)
        # # print(rot.shape)
        # left_rot = R.from_quat(left_rot) 
        # curr_left_rpy = batched_R_to_rpy(left_rot.as_matrix())
        # curr_left_ee_pose = np.concatenate([left_ee_pose[:, :3], curr_left_rpy], axis=1)[0]

        # right_rot = np.concatenate([
        #     right_ee_pose[:, 4:],
        #     right_ee_pose[:, 3:4]
        # ], axis=1)
        # right_rot = R.from_quat(right_rot)
        # curr_right_rpy = batched_R_to_rpy(right_rot.as_matrix())
        # curr_right_ee_pose = np.concatenate([right_ee_pose[:, :3], curr_right_rpy], axis=1)[0]
        
        # # Try to extract left and right eef poses, predict eef pose is in world frame
        left_pos = unnormalized_actions["action.left_eef_position"]
        left_rot = unnormalized_actions["action.left_eef_rotation"]
        if isinstance(left_pos, torch.Tensor):
            left_pos = left_pos.cpu().numpy()
        if isinstance(left_rot, torch.Tensor):
            left_rot = left_rot.cpu().numpy()
        left_delta_ee_pose = np.concatenate([left_pos, left_rot], axis=1)
        left_delta_ee_pose = to_pose(left_delta_ee_pose) # (batch_size, 4, 4)
        
    
        right_pos = unnormalized_actions["action.right_eef_position"]
        right_rot = unnormalized_actions["action.right_eef_rotation"]
        if isinstance(right_pos, torch.Tensor):
            right_pos = right_pos.cpu().numpy()
        if isinstance(right_rot, torch.Tensor):
            right_rot = right_rot.cpu().numpy()
        right_delta_ee_pose = np.concatenate([right_pos, right_rot], axis=1)
        right_delta_ee_pose = to_pose(right_delta_ee_pose) # (batch_size, 4, 4)
        # # delta eef pose to abs eef pose in world frame
        # pred_left_ee_pose = delta2abs(left_delta_ee_pose, curr_left_ee_pose)[1:]
        # pred_right_ee_pose = delta2abs(right_delta_ee_pose, curr_right_ee_pose)[1:]
        pred_left_ee_pose = main_cam_inv @ left_delta_ee_pose @ left_wrist_offset
        pred_right_ee_pose = main_cam_inv @ right_delta_ee_pose @ right_wrist_offset
        pred_left_ee_pose = cam_frame_poses_to_world_frame(pred_left_ee_pose)
        pred_right_ee_pose = cam_frame_poses_to_world_frame(pred_right_ee_pose)
        # quatenion
        left_rmatrix = pred_left_ee_pose[:, :3, :3]
        right_rmatrix = pred_right_ee_pose[:, :3, :3]
        left_rot_quat = R.from_matrix(left_rmatrix).as_quat()
        right_rot_quat = R.from_matrix(right_rmatrix).as_quat()
        left_rot_wxyz = np.concatenate([
                        left_rot_quat[..., 3:4], left_rot_quat[..., :3],
                    ], axis=-1)
        right_rot_wxyz = np.concatenate([
                        right_rot_quat[..., 3:4], right_rot_quat[..., :3],
                    ], axis=-1)
        pred_left_ee_pose = np.concatenate([pred_left_ee_pose[:, :3, 3], left_rot_wxyz], axis=1)
        pred_right_ee_pose = np.concatenate([pred_right_ee_pose[:, :3, 3], right_rot_wxyz], axis=1)
        # world frame eef pose to cam frame eef pose
        if cam_extrinsics is not None:
            inv_cam_extrinsics = np.linalg.inv(cam_extrinsics)
            left_ee_in_world = np.eye(4)[np.newaxis].repeat(pred_left_ee_pose.shape[0], axis=0)
            right_ee_in_world = np.eye(4)[np.newaxis].repeat(pred_right_ee_pose.shape[0], axis=0)
            left_ee_in_world[:, :3, 3] = pred_left_ee_pose[:, :3]
            left_ee_in_world[:, :3, :3] = left_rmatrix
            right_ee_in_world[:, :3, 3] = pred_right_ee_pose[:, :3]
            right_ee_in_world[:, :3, :3] = right_rmatrix
            left_eef_in_cam = inv_cam_extrinsics @ left_ee_in_world
            right_eef_in_cam = inv_cam_extrinsics @ right_ee_in_world
            left_eef_trans_in_cam = left_eef_in_cam[:, :3, 3]
            right_eef_trans_in_cam = right_eef_in_cam[:, :3, 3]
            pred_3d = np.concatenate([left_eef_trans_in_cam, right_eef_trans_in_cam], axis=0).transpose(1, 0, 2)
        else:
            left_eef_in_cam = None
            right_eef_in_cam = None
            pred_3d = None

        # mano params
        left_mano_hand = unnormalized_actions["action.left_mano_hand_param"]
        right_mano_hand = unnormalized_actions["action.right_mano_hand_param"]
        mano_dim = left_mano_hand.shape[1]
        left_mano_hand = np.pad(left_mano_hand, ((0, 0), (0, MANO_PARAMS_LENGTH - mano_dim)), mode="constant")
        right_mano_hand = np.pad(right_mano_hand, ((0, 0), (0, MANO_PARAMS_LENGTH - mano_dim)), mode="constant")
        left_mano_hand = norm_hand_dof(left_mano_hand)
        right_mano_hand = norm_hand_dof(right_mano_hand)
        return pred_left_ee_pose, pred_right_ee_pose, left_mano_hand, right_mano_hand, left_eef_in_cam, right_eef_in_cam, pred_3d
    
    def infer(self, rgb_obs, left_finger_tip, right_finger_tip, 
              left_ee_pose, right_ee_pose, qpos, cam_intrinsics,
              language_instruction=None, task_name=None, 
              input_hand_dof=None, raw_width=1280, raw_height=720, cam_extrinsics=None):
        """Perform model inference
        
        Args:
            rgb_obs: Single RGB image (numpy array), will be resized and added to history
            left_finger_tip: Left finger tip position
            right_finger_tip: Right finger tip position
            left_ee_pose: Left end-effector pose
            right_ee_pose: Right end-effector pose
            qpos: Joint positions
            cam_intrinsics: Camera intrinsics matrix
            language_instruction: Optional language instruction
            task_name: Optional task name
            input_hand_dof: Optional input hand DOF flag
            raw_width: Image width
            raw_height: Image height
            cam_extrinsics: Optional camera extrinsics matrix
            
        Returns:
            dict: Formatted response with 'action' and 'vis' keys
        """
        actions = self.actions[self.action_index: (self.action_index+16)]
        # Get action keys from config
        modality_keys = [
            "action.left_eef_position",
            "action.left_eef_rotation",
            "action.right_eef_position",
            "action.right_eef_rotation",
            "action.left_mano_hand_param",
            "action.right_mano_hand_param",
            ]
        

        # Build action dict for unapply
        action_dict = {}
        action_idx = 0
        for key in modality_keys:
            if key.startswith("action."):
                subkey = key.replace("action.", "")
                # Get dimension from metadata
                # Fallback: assume common dimensions
                if "position" in subkey:
                    action_dim = 3
                elif "rotation" in subkey:
                    action_dim = 3  # or 6 for 6D rotation
                elif "gripper" in subkey:
                    action_dim = 1
                elif "mano_hand_param" in subkey:
                    action_dim = 6
                else:
                    action_dim = 1
                action_dict[key] = actions[:, action_idx:action_idx+action_dim]
                action_idx += action_dim
        pred_left_ee_pose, pred_right_ee_pose, left_mano_hand, right_mano_hand, \
            left_eef_in_cam, right_eef_in_cam, pred_3d = self.action_post_process(action_dict, left_ee_pose, right_ee_pose, cam_extrinsics)
        
        # Convert to numpy
        pred_left_ee_pose = self.tensor_to_numpy(pred_left_ee_pose)
        pred_right_ee_pose = self.tensor_to_numpy(pred_right_ee_pose)
        left_mano_hand = self.tensor_to_numpy(left_mano_hand)
        right_mano_hand = self.tensor_to_numpy(right_mano_hand)
        
        self.action_index += 1 # update action timestamp index
        return {
            "action": {
                "left_ee_pose": pred_left_ee_pose.tolist(),
                "right_ee_pose": pred_right_ee_pose.tolist(),
                "left_mano_hand": left_mano_hand.tolist(),
                "right_mano_hand": right_mano_hand.tolist(),
            },
            "vis": {
                "left_ee_trans_cam": self.tensor_to_numpy(left_eef_in_cam).tolist() if left_eef_in_cam is not None else None,
                "right_ee_trans_cam": self.tensor_to_numpy(right_eef_in_cam).tolist() if right_eef_in_cam is not None else None,
                "pred_3d": self.tensor_to_numpy(pred_3d).tolist() if pred_3d is not None else None,
            }
        }

if __name__ == "__main__":
    config_path = f"/home/asus/project/EgoVLA_Release/ckpts/gr00t/config.yaml"
    model_path = f"/home/asus/project/EgoVLA_Release/ckpts/gr00t/pytorch_model.pt"
    hf_parser = HfArgumentParser((VLAModelArguments, VLADataArguments, VLATrainingArguments))
    model_args, data_args, training_args = hf_parser.parse_args_into_dataclasses()
    wam = WAMInterface.setup(config_path, model_path, model_args, data_args, training_args)
    import pdb; pdb.set_trace()