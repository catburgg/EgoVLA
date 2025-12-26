import sys
import os
import numpy as np
from pathlib import Path
import time
from tqdm import tqdm
import torch

# 添加项目路径
sys.path.append('/mnt/home/zhangxuheng/code/world_model/EgoVLA/')

print("正在导入模块...")
start_time = time.time()

# 先导入基础模块，避免 MANO 模型路径问题
try:
    from human_plan.dataset_preprocessing.otv_isaaclab.utils import (
        get_all_seqs,
        load_episode_data,
        parse_single_seq_hand
    )
    print("✓ 基础模块导入成功")
except Exception as e:
    print(f"✗ 基础模块导入失败: {e}")
    print("提示: 可能需要先设置 MANO 模型路径")

# 导入 MANO 相关函数（可能因为模型路径问题失败，但先尝试）
try:
    from human_plan.utils.mano.forward import mano_forward_retarget
    from llava.data.utils import denorm_hand_dof
    from human_plan.dataset_preprocessing.utils.mano_utils import mano_to_inspire_mapping
    print("✓ MANO 相关模块导入成功")
    MANO_AVAILABLE = True
except Exception as e:
    print(f"⚠ MANO 相关模块导入失败: {e}")
    print("提示: 将使用简化版本实现")
    MANO_AVAILABLE = False

print(f"模块导入完成 (耗时: {time.time() - start_time:.2f}秒)")

# 数据路径
DATASET_ROOT = "/mnt/project/public/world_model/RawData/EgoVLA_SIM"

print("\n数据路径:", DATASET_ROOT)
print("路径存在:", os.path.exists(DATASET_ROOT))

