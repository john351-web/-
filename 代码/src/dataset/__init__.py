# Last modified: 2024-04-16
#
# Copyright 2023 Bingxin Ke, ETH Zurich. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# --------------------------------------------------------------------------
# If you find this code useful, we kindly ask you to cite our paper in your work.
# Please find bibtex at: https://github.com/prs-eth/Marigold#-citation
# If you use or adapt this code, please attribute to https://github.com/prs-eth/marigold.
# More information about the method can be found at https://marigoldmonodepth.github.io
# --------------------------------------------------------------------------

import os

from .base_depth_dataset import BaseDepthDataset, get_pred_name, DatasetMode  # noqa: F401
from .diode_dataset import DIODEDataset
from .eth3d_dataset import ETH3DDataset
from .hypersim_dataset import HypersimDataset
from .kitti_dataset import KITTIDataset
from .nyu_dataset import NYUDataset
from .scannet_dataset import ScanNetDataset
from .vkitti_dataset import VirtualKITTIDataset


dataset_name_class_dict = {
    "hypersim": HypersimDataset,
    "vkitti": VirtualKITTIDataset,
    "nyu_v2": NYUDataset,
    "kitti": KITTIDataset,
    "eth3d": ETH3DDataset,
    "diode": DIODEDataset,
    "scannet": ScanNetDataset,
}


def get_dataset(
    cfg_data_split, base_data_dir: str, mode: DatasetMode, **kwargs
) -> BaseDepthDataset:
    #cfg_data_split：数据集配置。
    # base_data_dir：基础数据目录，类型为字符串。
    # mode：数据集模式，类型为 DatasetMode。
    # **kwargs：其他关键字参数。
    # print("cfg_data_split:", cfg_data_split)
    # print("base_data_dir:", base_data_dir)
    # print("mode:", mode)
    # print("kwargs:", kwargs)
    if "mixed" == cfg_data_split.name:#cfg_data_split.name 是否等于 "mixed
        assert DatasetMode.TRAIN == mode, "Only training mode supports mixed datasets."
        #断言 mode 是否为 DatasetMode.TRAIN，
        #如果不是则抛出异常并显示错误信息 "Only training mode supports mixed datasets
        dataset_ls = [
            get_dataset(_cfg, base_data_dir, mode, **kwargs)
            for _cfg in cfg_data_split.dataset_list
        ]
        #如果 mode 为 DatasetMode.TRAIN，
        #使用列表推导式对 cfg_data_split.dataset_list 中的每个配置 _cfg 调用 get_dataset 函数，
        #生成数据集对象的列表 dataset_ls
        return dataset_ls
    elif cfg_data_split.name in dataset_name_class_dict.keys():
        #检查 cfg_data_split.name 是否在 dataset_name_class_dict 的键中
        dataset_class = dataset_name_class_dict[cfg_data_split.name]
        #如果 cfg_data_split.name 在 dataset_name_class_dict 的键中，获取对应的数据集类 dataset_class
        # print("dataset_class:", dataset_class)
        # print("cfg_data_split.filenames:", cfg_data_split.filenames)
        dataset = dataset_class(
            mode=mode,#数据集模式
            filename_ls_path=cfg_data_split.filenames,#文件名列表路径，从 cfg_data_split.filenames 获取
            dataset_dir=os.path.join(base_data_dir, cfg_data_split.dir),
            #数据集目录，通过拼接 base_data_dir 和 cfg_data_split.dir 获取
            **cfg_data_split,#将 cfg_data_split 的其他属性作为关键字参数传入
            **kwargs,
        )
        # print("cfg_data_split.filenames:",cfg_data_split.filenames)
        # print("dataset_dir:",os.path.join(base_data_dir, cfg_data_split.dir))
    else:
        raise NotImplementedError

    return dataset
