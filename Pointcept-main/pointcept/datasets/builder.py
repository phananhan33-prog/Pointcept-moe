"""
Dataset Builder

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

from pointcept.utils.registry import Registry

# 1. 定义数据集注册表
DATASETS = Registry("datasets")

# 2. [关键缺失] 定义数据变换注册表
TRANSFORMS = Registry("transforms")


def build_dataset(cfg):
    """Build datasets."""
    return DATASETS.build(cfg)