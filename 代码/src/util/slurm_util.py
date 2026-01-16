# Author: Bingxin Ke
# Last modified: 2024-02-22

import os


def is_on_slurm():
    cluster_name = os.getenv("SLURM_CLUSTER_NAME")
    is_on_slurm = cluster_name is not None
    return is_on_slurm


def get_local_scratch_dir():
    local_scratch_dir = os.getenv("TMPDIR")
    return local_scratch_dir
#os.getenv("TMPDIR"): 这是 os 模块中的一个函数，用于获取环境变量 TMPDIR 的值。
#如果 TMPDIR 环境变量存在，它会返回这个环境变量的值；如果 TMPDIR 不存在，它会返回 None
