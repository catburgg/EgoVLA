import numpy as np
import torch

from scipy.spatial.transform import Rotation as R

from human_plan.utils.mano.forward import mano_forward, mano_forward_retarget
from human_plan.utils.mano.model import mano_left, mano_right
from human_plan.dataset_preprocessing.utils.mano_utils import (
  mano_to_inspire_mapping
)
from human_plan.utils.mano.constants import (
    LEFT_PELVIS, RIGHT_PELVIS,
    LEFT_AXIS_TRANSFORMATION_RETARGET_ISAACLAB,
    RIGHT_AXIS_TRANSFORMATION_RETARGET_ISAACLAB,
    LEFT_RETARGET_MANO_TRANSFORMATION, RIGHT_RETARGET_MANO_TRANSFORMATION,
    LEFT_AXIS_TRANSFORMATION_RETARGET, RIGHT_AXIS_TRANSFORMATION_RETARGET,
)
from human_plan.utils.nn_retarget import (
    HandActuationNet,
    infer,
)
EGOVLA_EEF_OFFSET = np.array(
    [[0, -1, 0, 0],
     [-1, 0, 0, 0],
     [0, 0, -1, 0],
     [0, 0, 0, 1]],
    dtype=np.float32,
)

CAMERA_EXTRINSIC_WORLD_T_CAM = np.array(
    [[ 6.4278764e-01,  8.0863828e-18,  7.6604444e-01,  9.0000004e-02],
    [ 8.5968804e-22,  1.0000000e+00,  1.2132713e-16,  0.0000000e+00],
    [-7.6604444e-01,  2.1458868e-17,  6.4278764e-01,  1.7000000e+00],
    [ 0.0000000e+00,  0.0000000e+00,  0.0000000e+00,  1.0000000e+00]],
    dtype=np.float32,
)

RIGHT_PELVIS = RIGHT_PELVIS.detach().cpu().numpy()
LEFT_PELVIS = LEFT_PELVIS.detach().cpu().numpy()

# ------------------ 基础工具：wrist6 <-> T(4x4) ------------------
def wrist6_to_T(w6: np.ndarray) -> np.ndarray:
    w6 = np.asarray(w6, dtype=np.float32).reshape(-1, 6)
    t = w6[:, :3]
    rpy = w6[:, 3:6]
    Rm = R.from_euler("xyz", rpy, degrees=False).as_matrix().astype(np.float32)
    T = np.zeros((w6.shape[0], 4, 4), dtype=np.float32)
    T[:, :3, :3] = Rm
    T[:, :3, 3] = t
    T[:, 3, 3] = 1.0
    return T

def T_to_wrist6(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float32).reshape(-1, 4, 4)
    t = T[:, :3, 3]
    rpy = R.from_matrix(T[:, :3, :3]).as_euler("xyz", degrees=False).astype(np.float32)
    return np.concatenate([t, rpy], axis=1).astype(np.float32)

# ------------------ (1) eef.left/right.wrist(world) -> eef.state(cam/raw 12D) ------------------
def wrist_world_to_eef_state_cam_raw(
    wrist_left_world6: np.ndarray,
    wrist_right_world6: np.ndarray,
 ) -> np.ndarray:
    """human_eef 的逆：从 (wrist_in_world 6D) 反推出 eef.state (raw cam 6D concat)."""
    print(CAMERA_EXTRINSIC_WORLD_T_CAM)
    wl = np.asarray(wrist_left_world6, np.float32).reshape(-1, 6)
    wr = np.asarray(wrist_right_world6, np.float32).reshape(-1, 6)
    assert wl.shape[0] == wr.shape[0]
    Tn = wl.shape[0]
    world_T_cam = np.asarray(CAMERA_EXTRINSIC_WORLD_T_CAM, np.float32)
    if world_T_cam.ndim == 2:
        world_T_cam = np.repeat(world_T_cam.reshape(1, 4, 4), Tn, axis=0)
    cam_T_world = np.linalg.inv(world_T_cam).astype(np.float32)
    TwL_world = wrist6_to_T(wl)
    TwR_world = wrist6_to_T(wr)
    # wrist_in_cam
    TwL_cam = cam_T_world @ TwL_world
    TwR_cam = cam_T_world @ TwR_world
    # raw before offset: wrist_in_cam = T_raw @ eef_offset  =>  T_raw = wrist_in_cam @ inv(eef_offset)
    off_inv = np.linalg.inv(np.asarray(EGOVLA_EEF_OFFSET, np.float32).reshape(4, 4)).astype(np.float32)
    TwL_raw = TwL_cam @ off_inv
    TwR_raw = TwR_cam @ off_inv
    left_raw6 = T_to_wrist6(TwL_raw)
    right_raw6 = T_to_wrist6(TwR_raw)
    return np.concatenate([left_raw6, right_raw6], axis=1).astype(np.float32)

# ------------------ (2) eef.state(cam/raw 12D) -> ee_pose(cam) ------------------
def eef_state_to_ee_pose_cam(
    eef_state_cam_12: np.ndarray
 ) -> tuple[np.ndarray, np.ndarray]:
    st = np.asarray(eef_state_cam_12, np.float32).reshape(-1, 12)
    left6 = st[:, :6]
    right6 = st[:, 6:]
    left_pose = wrist6_to_T(left6)
    right_pose = wrist6_to_T(right6)
    return left_pose, right_pose

# ------------------ (3) ee_pose(cam) -> optimized_mano_rot/trans（写死 axis_T/pelvis） ------------------
def ee_pose_to_mano_root_se3_otv(
    ee_pose: np.ndarray,
    *,
    is_right: bool,
 ) -> tuple[np.ndarray, np.ndarray]:
    ee_pose = np.asarray(ee_pose, np.float32).reshape(-1, 4, 4)
    axis_T = RIGHT_AXIS_TRANSFORMATION_RETARGET_ISAACLAB if is_right else LEFT_AXIS_TRANSFORMATION_RETARGET_ISAACLAB
    pelvis = RIGHT_PELVIS if is_right else LEFT_PELVIS
    global_rot_mat = ee_pose[:, :3, :3].astype(np.float32) @ axis_T.numpy().astype(np.float32)
    optimized_mano_rot = R.from_matrix(global_rot_mat).as_rotvec().astype(np.float32)
    optimized_mano_trans = (ee_pose[:, :3, 3].astype(np.float32) - pelvis.reshape(1, 3)).astype(np.float32)
    return optimized_mano_rot, optimized_mano_trans

# ------------------ 端到端封装 ------------------
def wrist_world6_to_mano_root_se3_end2end(
    wrist_left_world6: np.ndarray,
    wrist_right_world6: np.ndarray,
 ) -> dict:
    """端到端：wrist(world)->state(cam/raw)->ee_pose(cam)->mano root rot/trans"""
    eef_state = wrist_world_to_eef_state_cam_raw(
        wrist_left_world6, wrist_right_world6,
    )
    left_pose, right_pose = eef_state_to_ee_pose_cam(eef_state)
    left_rot, left_trans = ee_pose_to_mano_root_se3_otv(left_pose, is_right=False)
    right_rot, right_trans = ee_pose_to_mano_root_se3_otv(right_pose, is_right=True)
    return {
        "left_optimized_mano_rot": left_rot,
        "left_optimized_mano_trans": left_trans,
        "right_optimized_mano_rot": right_rot,
        "right_optimized_mano_trans": right_trans,
    }


def _batched_rpy_to_R(rpy: np.ndarray) -> np.ndarray:
    return R.from_euler("xyz", rpy, degrees=False).as_matrix().astype(np.float32)

def _apply_R_about_point(points: np.ndarray, R: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (R @ (points - p).T).T + p

def _err_stats(A, B, name):
    diff = A - B
    l2 = np.linalg.norm(diff, axis=-1)
    print(f"[{name}] max|.|={np.max(np.abs(diff)):.6g}, mean|.|={np.mean(np.abs(diff)):.6g}, maxL2={l2.max():.6g}, meanL2={l2.mean():.6g}")

def mano_in_wrist_to_retarget_keypoints(
    mano_in_wrist_left: np.ndarray,
    mano_in_wrist_right: np.ndarray,
    wrist_world_left_6: np.ndarray,
    wrist_world_right_6: np.ndarray,
    *,
    global_trans_left: np.ndarray,
    global_rot_left: np.ndarray,
    global_trans_right: np.ndarray,
    global_rot_right: np.ndarray,
    scale: float = 1.5,
 ) -> tuple[np.ndarray, np.ndarray]:
    """
    返回：(retarget_left, retarget_right)，shape 均为 (T,21,3)。
    核心分两步：
      (A) wrist->cam: mano_in_cam = wrist_in_cam * mano_in_wrist （wrist_in_cam 由 wrist_world 与 cam_pose 反推）
      (B) cam->retarget: undo(scale+global SE(3)) + subtract pelvis + wrist zero + const mats
    """
    def wrist_world_to_cam(wrist_world_6: np.ndarray) -> np.ndarray:
        pos = wrist_world_6[:, :3].astype(np.float32)
        rpy = wrist_world_6[:, 3:6].astype(np.float32)
        Rw = _batched_rpy_to_R(rpy)
        Tw = np.zeros((len(wrist_world_6), 4, 4), dtype=np.float32)
        Tw[:, :3, :3] = Rw
        Tw[:, :3, 3] = pos
        Tw[:, 3, 3] = 1.0
        cam_in_world = np.linalg.inv(CAMERA_EXTRINSIC_WORLD_T_CAM).astype(np.float32)
        return cam_in_world @ Tw  # (T,4,4)
    
    def wrist_to_cam_points(mano_wrist: np.ndarray, wrist_in_cam: np.ndarray) -> np.ndarray:
        T = mano_wrist.shape[0]
        mano_h = np.concatenate([mano_wrist, np.ones((T, 21, 1), dtype=np.float32)], axis=-1)
        out = (wrist_in_cam @ mano_h.transpose(0, 2, 1)).transpose(0, 2, 1)
        return out[:, :, :3].astype(np.float32)
    
    def cam_points_to_retarget(
        mano_cam: np.ndarray,
        is_right: bool,
        global_rot_vec: np.ndarray,
        global_trans: np.ndarray,
    ) -> np.ndarray:
        """把 mano_forward(+global) 空间的 joints(=mano_cam 这一组点) 变成 mano_forward_retarget 输出。"""
        J = mano_cam.astype(np.float32).copy()
        rvec = np.array(global_rot_vec, dtype=np.float32).reshape(3)
        t = np.array(global_trans, dtype=np.float32).reshape(1, 3)
        Rg = R.from_rotvec(rvec).as_matrix().astype(np.float32)
        pelvis = (RIGHT_PELVIS if is_right else LEFT_PELVIS).detach().cpu().numpy().astype(np.float32).reshape(1, 3)
        mano_retarget_rot = (RIGHT_RETARGET_MANO_TRANSFORMATION if is_right else LEFT_RETARGET_MANO_TRANSFORMATION).detach().cpu().numpy().astype(np.float32).reshape(3, 3)
        axis_T = (RIGHT_AXIS_TRANSFORMATION_RETARGET if is_right else LEFT_AXIS_TRANSFORMATION_RETARGET).detach().cpu().numpy().astype(np.float32).reshape(3, 3)
        # 0) undo scaling about wrist (sample 的 mano_keypoints 用过 1.5)
        wrist = J[:, 0:1].copy()
        J = (J - wrist) / float(scale) + wrist
        # 1) remove transl
        J = J - t.reshape(1, 1, 3)
        # 2) remove global orient about wrist
        wrist = J[:, 0:1].copy()
        J = np.stack([_apply_R_about_point(J[i], Rg.T, wrist[i]) for i in range(J.shape[0])], axis=0)
        # 3) subtract pelvis
        J = J - pelvis.reshape(1, 1, 3)
        # 4) wrist to origin
        J = J - J[:, 0:1]
        # 5) constant transforms
        J = J @ mano_retarget_rot @ axis_T
        return J.astype(np.float32)
    
    wrist_in_cam_left = wrist_world_to_cam(wrist_world_left_6)
    wrist_in_cam_right = wrist_world_to_cam(wrist_world_right_6)
    mano_in_cam_left = wrist_to_cam_points(mano_in_wrist_left, wrist_in_cam_left)
    mano_in_cam_right = wrist_to_cam_points(mano_in_wrist_right, wrist_in_cam_right)
    ret_left = cam_points_to_retarget(mano_in_cam_left, False, global_rot_left, global_trans_left)
    ret_right = cam_points_to_retarget(mano_in_cam_right, True, global_rot_right, global_trans_right)
    return ret_left, ret_right

def obtain_qpos_from_mano_keypoints(left_ee_pose, right_ee_pose, left_mano_hand, right_mano_hand, hand_actuation_net):
    retarget = wrist_world6_to_mano_root_se3_end2end(left_ee_pose, right_ee_pose)
    kps_left_ret, kps_right_ret = mano_in_wrist_to_retarget_keypoints(left_mano_hand, right_mano_hand, left_ee_pose, 
        right_ee_pose, retarget["left_optimized_mano_trans"], retarget["left_optimized_mano_rot"], retarget["right_optimized_mano_trans"], retarget["right_optimized_mano_rot"])
    kps_left_ret = kps_left_ret[:, mano_to_inspire_mapping][:, 1:]
    kps_right_ret = kps_right_ret[:, mano_to_inspire_mapping][:, 1:]

    hand_dof = infer(
        hand_actuation_net, 
        kps_left_ret.reshape(-1, 15),
        kps_right_ret.reshape(-1, 15)
    )
    left_qpos_multi_step = hand_dof[:, :12]
    right_qpos_multi_step = hand_dof[:, 12:]
    left_qpos = left_qpos_multi_step[0]
    right_qpos = right_qpos_multi_step[0]

    return left_qpos, right_qpos