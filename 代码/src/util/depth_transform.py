# Author: Bingxin Ke
# Last modified: 2024-04-18

import torch
import logging


def get_depth_normalizer(cfg_normalizer):
    if cfg_normalizer is None:

        def identical(x):
            return x
        #如果 cfg_normalizer 为 None，
        #定义一个内部函数 identical，它接受一个参数 x 并返回 x 本身。这个函数不会对输入数据做任何变换。

        depth_transform = identical#将 depth_transform 设为 identical 函数。

    elif "scale_shift_depth" == cfg_normalizer.type:
        #检查 cfg_normalizer.type 是否等于 "scale_shift_depth"
        depth_transform = ScaleShiftDepthNormalizer(
            norm_min=cfg_normalizer.norm_min,
            norm_max=cfg_normalizer.norm_max,
            min_max_quantile=cfg_normalizer.min_max_quantile,
            clip=cfg_normalizer.clip,
        )
    else:
        raise NotImplementedError
    return depth_transform


class DepthNormalizerBase:
    is_absolute = None
    far_plane_at_max = None

    def __init__(
        self,
        norm_min=-1.0,
        norm_max=1.0,
    ) -> None:
        self.norm_min = norm_min
        self.norm_max = norm_max
        raise NotImplementedError

    def __call__(self, depth, valid_mask=None, clip=None):
        raise NotImplementedError

    def denormalize(self, depth_norm, **kwargs):
        # For metric depth: convert prediction back to metric depth
        # For relative depth: convert prediction to [0, 1]
        raise NotImplementedError


class ScaleShiftDepthNormalizer(DepthNormalizerBase):
    """
    Use near and far plane to linearly normalize depth,
        i.e. d' = d * s + t,
        where near plane is mapped to `norm_min`, and far plane is mapped to `norm_max`
    Near and far planes are determined by taking quantile values.
    使用近、远平面对深度进行线性归一化，
    即d' = d * s + t，
    其中近平面映射为' norm_min '，远平面映射为' norm_max '
    近平面和远平面通过取分位数值来确定。
    """

    is_absolute = False
    #是否为绝对值归一化
    far_plane_at_max = True
    #远平面是否在最大值处

    def __init__(
        self, norm_min=-1.0, norm_max=1.0, min_max_quantile=0.02, clip=True
    ) -> None:
        self.norm_min = norm_min
        self.norm_max = norm_max
        self.norm_range = self.norm_max - self.norm_min
        self.min_quantile = min_max_quantile
        self.max_quantile = 1.0 - self.min_quantile
        self.clip = clip
#       norm_min：归一化后的最小值，默认值为 -1.0。
#       norm_max：归一化后的最大值，默认值为 1.0。
#       min_max_quantile：用于确定近平面和远平面的分位数，默认值为 0.02。
#       clip：是否进行裁剪，默认值为 True。

    def __call__(self, depth_linear, valid_mask=None, clip=None):
        #depth_linear：线性深度数据。
        #valid_mask：有效掩码，默认为 None。
        #clip：是否进行裁剪
        clip = clip if clip is not None else self.clip
        #如果 clip 参数不是 None，则使用该参数值，否则使用实例属性 clip 的值

        if valid_mask is None:
            valid_mask = torch.ones_like(depth_linear).bool()
        valid_mask = valid_mask & (depth_linear > 0)
        #如果 valid_mask 为 None，则创建一个与 depth_linear 形状相同且全为 True 的掩码。
        #然后将 valid_mask 与 depth_linear > 0 进行按位与运算，得到有效的深度数据掩码

        # Debugging information
        # print("Depth Linear Shape:", depth_linear.shape)#自己加的
        # print("Valid Mask Shape:", valid_mask.shape)#自己加的
        # print("Valid Mask Sum (Number of True values):", valid_mask.sum().item())#自己加的
    
        # # Apply the mask to depth_linear
        # masked_depth_linear = depth_linear[valid_mask]#自己加的
        # print("Masked Depth Linear Shape:", masked_depth_linear.shape)#自己加的
        # if masked_depth_linear.numel() == 0:#自己加的
        #     raise ValueError("Empty tensor passed to quantile computation")#自己加的
        



        # Take quantiles as min and max
        _min, _max = torch.quantile(
            depth_linear[valid_mask],
            torch.tensor([self.min_quantile, self.max_quantile]),
        )
        #计算 depth_linear 中有效数据的分位数，得到近平面 _min 和远平面 _max

        # scale and shift
        depth_norm_linear = (depth_linear - _min) / (
            _max - _min
        ) * self.norm_range + self.norm_min
        #使用公式 d' = (d - min) / (max - min) * norm_range + norm_min 对深度数据进行归一化

        if clip:
            depth_norm_linear = torch.clip(
                depth_norm_linear, self.norm_min, self.norm_max
            )
            #如果 clip 为 True，则将归一化后的深度数据裁剪到 norm_min 和 norm_max 之间

        return depth_norm_linear#返回归一化后的深度数据

    def scale_back(self, depth_norm):
        # scale to [0, 1]
        depth_linear = (depth_norm - self.norm_min) / self.norm_range
        return depth_linear
    #将归一化后的深度数据缩放回 [0, 1] 范围

    def denormalize(self, depth_norm, **kwargs):
        logging.warning(f"{self.__class__} is not revertible without GT")
        return self.scale_back(depth_norm=depth_norm)
    #将归一化后的深度数据反归一化
