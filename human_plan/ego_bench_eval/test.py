from starVLA.utils.rotation_convert import batched_R_to_rpy
from starVLA.utils.rotation_convert import batched_rpy_to_R
import torch
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
from human_plan.utils.mano.constants import (
  RIGHT_AXIS_TRANSFORMATION_RETARGET_ISAACLAB,
  LEFT_AXIS_TRANSFORMATION_RETARGET_ISAACLAB,
  LEFT_PELVIS,
  RIGHT_PELVIS
)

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
def ee_pose_from_mano_pose_rotmat(
  mano_rot_mat, mano_trans, is_right  
):
  # 自动处理 CUDA 张量转换为 numpy
  if isinstance(mano_rot_mat, torch.Tensor):
    mano_rot_mat = mano_rot_mat.detach().cpu().numpy()
  if isinstance(mano_trans, torch.Tensor):
    mano_trans = mano_trans.detach().cpu().numpy()

  retarget_axis_transformation = RIGHT_AXIS_TRANSFORMATION_RETARGET_ISAACLAB if is_right else \
    LEFT_AXIS_TRANSFORMATION_RETARGET_ISAACLAB
  pelvis = RIGHT_PELVIS if is_right else LEFT_PELVIS

  ee_rot = mano_rot_mat @ np.linalg.inv(retarget_axis_transformation.cpu().numpy())
  global_trans = mano_trans + pelvis.cpu().numpy()

  transformation = np.zeros((mano_rot_mat.shape[0], 4, 4))
  transformation[:, -1, -1] = 1
  transformation[..., :3, :3] = ee_rot
  transformation[..., :3, -1] = global_trans
  ee_rpy = batched_R_to_rpy(transformation[:, :3, :3])
  import pdb; pdb.set_trace()
  world_frame_transformation = cam_frame_poses_to_world_frame(transformation)

  ee_rot_quat = R.from_matrix(world_frame_transformation[:, :3, :3])
  # xyz W
  ee_rot_quat = ee_rot_quat.as_quat()
  ee_rot_quat_wxyz = np.concatenate([
    ee_rot_quat[..., 3:4], ee_rot_quat[..., :3],
  ], axis=-1)

  world_frame_trans = world_frame_transformation[:, :3, -1]

  ee_pose_isaaclab = np.concatenate([
    world_frame_trans, ee_rot_quat_wxyz
  ], axis=-1)

  return ee_pose_isaaclab

if __name__ == "__main__":
    data = pd.read_parquet("/mnt/project/world_model/data/RobotData/EgoVLA/data/chunk-000/episode_000000.parquet")
    left_3d = np.stack(data["observation.state"])[:, 4:7]
    right_3d = np.stack(data["observation.state"])[:, 7:10]
    left_rot_3d = np.stack(data["observation.state"])[:, 10:13]
    right_rot_3d = np.stack(data["observation.state"])[:, 13:16]
    rot = R.from_rotvec(left_rot_3d)  # rotvec = axis * angle
    left_euler = rot.as_euler('xyz', degrees=False) 
    right_rot = R.from_rotvec(right_rot_3d)
    right_euler = right_rot.as_euler('xyz', degrees=False)
    left_rot_matrix = batched_rpy_to_R(left_euler)
    right_rot_matrix = batched_rpy_to_R(right_euler)
    left_cam_pose = np.stack(data['eef.state'])
    import pdb; pdb.set_trace()
    left_ee_pose = ee_pose_from_mano_pose_rotmat(left_rot_matrix, left_3d, is_right=False)
    right_ee_pose = ee_pose_from_mano_pose_rotmat(right_rot_matrix, right_3d, is_right=True)

    import pdb; pdb.set_trace()
