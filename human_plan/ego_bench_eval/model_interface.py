import base64
from operator import le
import numpy as np
import cv2
import torch
from collections import deque
from omegaconf import OmegaConf
from PIL import Image
from transformers import HfArgumentParser
# from llava.data.utils import (
#   norm_hand_dof,
#   denorm_hand_dof
# )

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework import build_framework
from starVLA.dataloader.gr00t_lerobot.datasets import build_vlm_inputs, build_Qwen3_inputs, build_florence_inputs, get_processor
from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn, collate_fn_Qwen3
from starVLA.utils.rotation_convert import delta2abs

from human_plan.utils.mano.forward import (
   mano_forward_retarget
)
# from human_plan.vila_eval.utils.load_model import load_model_eval
# from human_plan.ego_bench_eval.utils import (
#     process_proprio_input,
#     process_input,
#     ik_eval_single_step,
#     get_language_instruction,
#     smooth_action,
#     repeat_action
# )
# from human_plan.dataset_preprocessing.utils.mano_utils import (
#   mano_to_inspire_mapping
# )
# from human_plan.utils.nn_retarget import (
#     HandActuationNet,
#     infer,
# )
from human_plan.vila_train.args import (
    VLATrainingArguments, VLAModelArguments, VLADataArguments
)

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
        self.smooth_weight = model_args.smooth_weight
        self.hand_smooth_weight = model_args.hand_smooth_weight
        self.hist_len = data_args.predict_future_step * data_args.future_index
        self.future_index = data_args.future_index
        
        self._init_history_buffers()
    
    def _init_history_buffers(self):
        """Initialize history buffers for images"""
        self.rgb_obs_hist = deque(maxlen=120)  # Image history
        self.action_hist_left_arm = deque(maxlen=self.hist_len)
        self.action_hist_right_arm = deque(maxlen=self.hist_len)
        self.action_hist_left_hand = deque(maxlen=self.hist_len)
        self.action_hist_right_hand = deque(maxlen=self.hist_len)
    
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
        """Perform model inference with internal history management and action smoothing
        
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
            action_dict = ik_eval_single_step(raw_data_dict, self.model, self.tokenizer)
        
        # Extract raw actions
        left_ee_pose = self.tensor_to_numpy(action_dict["left_ee_pose"])
        right_ee_pose = self.tensor_to_numpy(action_dict["right_ee_pose"])
        left_qpos_multi_step = self.tensor_to_numpy(action_dict["left_qpos_multi_step"])
        right_qpos_multi_step = self.tensor_to_numpy(action_dict["right_qpos_multi_step"])
        
        # Apply repeat_action and add to history
        self.action_hist_left_arm.append(repeat_action(left_ee_pose, self.future_index))
        self.action_hist_right_arm.append(repeat_action(right_ee_pose, self.future_index))
        self.action_hist_left_hand.append(repeat_action(left_qpos_multi_step, self.future_index))
        self.action_hist_right_hand.append(repeat_action(right_qpos_multi_step, self.future_index))
        
        # Smooth actions
        smoothed_left_ee_pose = smooth_action(self.hist_len, self.smooth_weight, self.action_hist_left_arm)
        smoothed_right_ee_pose = smooth_action(self.hist_len, self.smooth_weight, self.action_hist_right_arm)
        smoothed_left_qpos = smooth_action(self.hist_len, self.hand_smooth_weight, self.action_hist_left_hand)
        smoothed_right_qpos = smooth_action(self.hist_len, self.hand_smooth_weight, self.action_hist_right_hand)
        
        return {
            "action": {
                "left_ee_pose": smoothed_left_ee_pose.tolist(),
                "right_ee_pose": smoothed_right_ee_pose.tolist(),
                "left_qpos_multi_step": smoothed_left_qpos.tolist(),
                "right_qpos_multi_step": smoothed_right_qpos.tolist(),
            },
            "vis": {
                "left_ee_trans_cam": self.tensor_to_numpy(action_dict["left_ee_trans_cam"]).tolist(),
                "right_ee_trans_cam": self.tensor_to_numpy(action_dict["right_ee_trans_cam"]).tolist(),
                "pred_3d": self.tensor_to_numpy(action_dict["pred_3d"]).tolist(),
            }
        }

class WAMInterface(ModelInterface):
    """WAM inference implementation"""
    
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

        # self.hand_actuation_net = HandActuationNet(
        #     input_dim=30, output_dim=12 * 2
        # ) 
        # self.hand_actuation_net.load_state_dict(
        #     torch.load("hand_actuation_net.pth")
        # )
        # self.hand_actuation_net.to("cuda")
        
        self.model_args = model_args
        self.data_args = data_args
        self.training_args = training_args
        self.data_args.sep_query_token = self.model_args.sep_query_token
        self.smooth_weight = model_args.smooth_weight
        self.hand_smooth_weight = model_args.hand_smooth_weight
        self.hist_len = data_args.predict_future_step * data_args.future_index
        self.future_index = data_args.future_index
        
        self._init_history_buffers()
    
    def _init_history_buffers(self):
        """Initialize history buffers for images and actions"""
        self.rgb_obs_hist = deque(maxlen=120)  # Image history
        self.action_hist_left_arm = deque(maxlen=self.hist_len)
        self.action_hist_right_arm = deque(maxlen=self.hist_len)
        self.action_hist_left_hand = deque(maxlen=self.hist_len)
        self.action_hist_right_hand = deque(maxlen=self.hist_len)
    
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
        # Unapply transforms
        unnormalized_actions = self.transforms.unapply(action_dict)
        
        # Convert to numpy and format output similar to EgoVLAInterface
        # Extract first step action for return
        curr_left_ee_pose = left_ee_pose
        curr_right_ee_pose = right_ee_pose
        
        # Try to extract left and right eef poses, predict eef pose is in world frame
        left_pos = unnormalized_actions["action.left_eef_position"]
        left_rot = unnormalized_actions["action.left_eef_rotation"]
        if isinstance(left_pos, torch.Tensor):
            left_pos = left_pos.cpu().numpy()
        if isinstance(left_rot, torch.Tensor):
            left_rot = left_rot.cpu().numpy()
        if isinstance(left_pos, np.ndarray) and len(left_pos.shape) > 1:
            left_pos = left_pos[0]
        if isinstance(left_rot, np.ndarray) and len(left_rot.shape) > 1:
            left_rot = left_rot[0]
        left_delta_ee_pose = np.concatenate([left_pos, left_rot])
    
        right_pos = unnormalized_actions["action.right_eef_position"]
        right_rot = unnormalized_actions["action.right_eef_rotation"]
        if isinstance(right_pos, torch.Tensor):
            right_pos = right_pos.cpu().numpy()
        if isinstance(right_rot, torch.Tensor):
            right_rot = right_rot.cpu().numpy()
        if isinstance(right_pos, np.ndarray) and len(right_pos.shape) > 1:
            right_pos = right_pos[0]
        if isinstance(right_rot, np.ndarray) and len(right_rot.shape) > 1:
            right_rot = right_rot[0]
        right_delta_ee_pose = np.concatenate([right_pos, right_rot])
        # delta eef pose to abs eef pose in world frame
        left_ee_pose = delta2abs(left_delta_ee_pose, curr_left_ee_pose)[1:]
        right_ee_pose = delta2abs(right_delta_ee_pose, curr_right_ee_pose)[1:]

        # world frame eef pose to cam frame eef pose
        if cam_extrinsics is not None:
            inv_cam_extrinsics = np.linalg.inv(cam_extrinsics)
            left_eef_in_cam = inv_cam_extrinsics @ left_ee_pose
            right_eef_in_cam = inv_cam_extrinsics @ right_ee_pose
            pred_3d = np.concatenate([left_eef_in_cam, right_eef_in_cam], axis=0).transpose(1, 0, 2)
        else:
            left_eef_in_cam = None
            right_eef_in_cam = None
            pred_3d = None

        # mano params
        left_mano_hand = unnormalized_actions["action.left_mano_hand_param"]
        right_mano_hand = unnormalized_actions["action.left_mano_hand_param"]
        mano_dim = left_mano_hand.shape[1]
        left_mano_hand = np.pad(left_mano_hand, ((0, 0), (0, MANO_PARAMS_LENGTH - mano_dim)), mode="constant")
        right_mano_hand = np.pad(right_mano_hand, ((0, 0), (0, MANO_PARAMS_LENGTH - mano_dim)), mode="constant")

        return left_ee_pose, right_ee_pose, left_mano_hand, right_mano_hand, left_eef_in_cam, right_eef_in_cam, pred_3d

    # def mano_post_process(self, left_mano_hand, right_mano_hand):
    #     left_denormed_dof = denorm_hand_dof(
    #         left_mano_hand
    #     ).float()
    #     left_denormed_dof[..., 6:] = 0

    #     right_denormed_dof = denorm_hand_dof(
    #         right_mano_hand
    #     ).float()
    #     right_denormed_dof[..., 6:] = 0

    #     left_hand3d_kps_forretarget = mano_forward_retarget(
    #         left_denormed_dof,
    #         is_right=False
    #     ).detach()
    #     left_hand3d_kps_forretarget = left_hand3d_kps_forretarget[:, mano_to_inspire_mapping][:, 1:]

    #     right_hand3d_kps_forretarget = mano_forward_retarget(
    #         right_denormed_dof,
    #         is_right=True
    #     ).detach()
    #     right_hand3d_kps_forretarget = right_hand3d_kps_forretarget[:, mano_to_inspire_mapping][:, 1:]
        
    #     hand_dof = infer(
    #         self.hand_actuation_net, 
    #         left_hand3d_kps_forretarget.reshape(-1, 15),
    #         right_hand3d_kps_forretarget.reshape(-1, 15)
    #         )
    #     left_qpos_multi_step = hand_dof[:, :12]
    #     right_qpos_multi_step = hand_dof[:, 12:]
    #     return left_qpos_multi_step, right_qpos_multi_step
    
    # def repeat_smooth_action(self, action, right_ee_pose, left_qpos_multi_step, right_qpos_multi_step, future_index):
    #     self.action_hist_left_arm.append(repeat_action(action, future_index))
    #     self.action_hist_right_arm.append(repeat_action(right_ee_pose, self.future_index))
    #     self.action_hist_left_hand.append(repeat_action(left_qpos_multi_step, self.future_index))
    #     self.action_hist_right_hand.append(repeat_action(right_qpos_multi_step, self.future_index))
        
    #     # Smooth actions
    #     smoothed_left_ee_pose = smooth_action(self.hist_len, self.smooth_weight, self.action_hist_left_arm)
    #     smoothed_right_ee_pose = smooth_action(self.hist_len, self.smooth_weight, self.action_hist_right_arm)
    #     smoothed_left_qpos = smooth_action(self.hist_len, self.hand_smooth_weight, self.action_hist_left_hand)
    #     smoothed_right_qpos = smooth_action(self.hist_len, self.hand_smooth_weight, self.action_hist_right_hand)
    #     return smoothed_left_ee_pose, smoothed_right_ee_pose, smoothed_left_qpos, smoothed_right_qpos
    
    def infer(self, rgb_obs, left_finger_tip, right_finger_tip, 
              left_ee_pose, right_ee_pose, qpos, cam_intrinsics,
              language_instruction=None, task_name=None, 
              input_hand_dof=None, raw_width=1280, raw_height=720, cam_extrinsics=None):
        """Perform model inference with internal history management
        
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
            dict: Formatted response with 'action' and 'vis' keys
        """
        
        batch = self.prepare_inputs(rgb_obs, language_instruction, task_name)
        
        # Model inference
        action_output = self.model.predict_action(batch)
        
        # Extract normalized actions
        normalized_actions = torch.from_numpy(action_output["normalized_actions"][0])  # (action_horizon, action_dim)
        
        # Get action keys from config
        modality_keys = self.dataset.modality_configs.action_keys
        
        # Unapply transforms to get unnormalized actions
        # Build action dict for unapply
        action_dict = {}
        action_idx = 0
        for key in modality_keys:
            if key.startswith("action."):
                subkey = key.replace("action.", "")
                # Get dimension from metadata
                if hasattr(self.dataset.metadata.modalities.action, subkey):
                    action_dim = self.dataset.metadata.modalities.action[subkey].shape[0]
                else:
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
                
                action_dict[key] = normalized_actions[:, action_idx:action_idx+action_dim]
                action_idx += action_dim
        
        left_ee_pose, right_ee_pose, left_mano_hand, right_mano_hand, \
            left_eef_in_cam, right_eef_in_cam, pred_3d = self.action_post_process(action_dict, left_ee_pose, right_ee_pose, cam_extrinsics)    
        
        # left_qpos_multi_step, right_qpos_multi_step = self.mano_post_process(left_mano_hand, right_mano_hand)

        # smoothed_left_ee_pose, smoothed_right_ee_pose, smoothed_left_qpos, smoothed_right_qpos = self.repeat_smooth_action(left_ee_pose, right_ee_pose, left_qpos_multi_step, right_qpos_multi_step, future_index)
        
        return {
            "action": {
                "left_ee_pose": smoothed_left_ee_pose.tolist(),
                "right_ee_pose": smoothed_right_ee_pose.tolist(),
                "left_qpos_multi_step": smoothed_left_qpos.tolist(),
                "right_qpos_multi_step": smoothed_right_qpos.tolist(),
            },
            "vis": {
                "left_ee_trans_cam": left_eef_in_cam.tolist(),
                "right_ee_trans_cam": right_eef_in_cam.tolist(),
                "pred_3d": pred_3d.tolist(),
            }
        }

if __name__ == "__main__":
    base_path = "/mnt/project/world_model/checkpoints/gr00t_scratch_egovla_DiT-XL"
    config_path = f"{base_path}/config.yaml"
    model_path = f"{base_path}/checkpoints/steps_35000/pytorch_model.pt"
    hf_parser = HfArgumentParser((VLAModelArguments, VLADataArguments, VLATrainingArguments))
    model_args, data_args, training_args = hf_parser.parse_args_into_dataclasses()
    wam = WAMInterface.setup(config_path, model_path, model_args, data_args, training_args)
    import pdb; pdb.set_trace()