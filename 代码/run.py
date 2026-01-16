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
# More information about the method can be found at https://marigoldmonodepth.github.io
# --------------------------------------------------------------------------


import argparse #解析命令行参数
import logging
import os
from glob import glob

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from marigold import MarigoldPipeline

EXTENSION_LIST = [".jpg", ".jpeg", ".png"]


if "__main__" == __name__:
    logging.basicConfig(level=logging.INFO)
    #logging 模块用于记录程序的运行日志
    #level=logging.INFO 设置了日志的最低记录级别为 INFO

    # -------------------- Arguments --------------------
    parser = argparse.ArgumentParser(
        description="Run single-image depth estimation using Marigold."
    ) #描述程序的用途
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="prs-eth/marigold-lcm-v1-0",
        help="Checkpoint path or hub name.",
    )

    parser.add_argument(
        "--input_rgb_dir",
        type=str,
        required=True,
        help="Path to the input image folder.",
    )

    parser.add_argument(
        "--output_dir", type=str, required=True, help="Output directory."
    )

    # inference setting
    parser.add_argument(
        "--denoise_steps",
        type=int,
        default=None,
        help="Diffusion denoising steps, more steps results in higher accuracy but slower inference speed. For the original (DDIM) version, it's recommended to use 10-50 steps, while for LCM 1-4 steps.",
    )
    parser.add_argument(
        "--ensemble_size",
        type=int,
        default=5,
        help="Number of predictions to be ensembled, more inference gives better results but runs slower.",
    )
    parser.add_argument(
        "--half_precision",
        "--fp16",
        action="store_true",
        help="Run with half-precision (16-bit float), might lead to suboptimal result.",
    )

    # resolution setting
    parser.add_argument(
        "--processing_res",
        type=int,
        default=None,
        help="Maximum resolution of processing. 0 for using input image resolution. Default: 768.",
    )
    parser.add_argument(
        "--output_processing_res",
        action="store_true",
        help="When input is resized, out put depth at resized operating resolution. Default: False.",
    )
    parser.add_argument(
        "--resample_method",
        choices=["bilinear", "bicubic", "nearest"],
        default="bilinear",
        help="Resampling method used to resize images and depth predictions. This can be one of `bilinear`, `bicubic` or `nearest`. Default: `bilinear`",
    )

    # depth map colormap
    parser.add_argument(
        "--color_map",
        type=str,
        default="Spectral",
        help="Colormap used to render depth predictions.",
    )

    # other settings
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Reproducibility seed. Set to `None` for unseeded inference.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=0,
        help="Inference batch size. Default: 0 (will be set automatically).",
    )
    parser.add_argument(
        "--apple_silicon",
        action="store_true",
        help="Flag of running on Apple Silicon.",
    )

    args = parser.parse_args()

    checkpoint_path = args.checkpoint
    input_rgb_dir = args.input_rgb_dir
    output_dir = args.output_dir

    denoise_steps = args.denoise_steps
    ensemble_size = args.ensemble_size
    if ensemble_size > 15:
        logging.warning("Running with large ensemble size will be slow.")
    half_precision = args.half_precision

    processing_res = args.processing_res
    #从 args 中提取 processing_res 参数值。processing_res 表示图像处理时的分辨率
    match_input_res = not args.output_processing_res
    #从 args 中提取 output_processing_res 参数值，并取反赋值给 match_input_res。match_input_res 表示输出图像的分辨率是否与输入图像的分辨率匹配。
    #如果 output_processing_res 为 False，则 match_input_res 为 True
    if 0 == processing_res and match_input_res is False:
        #如果 processing_res 为 0 且 match_input_res 为 False，即在原始分辨率下处理图像且输出分辨率不匹配
        logging.warning(
            "Processing at native resolution without resizing output might NOT lead to exactly the same resolution, due to the padding and pooling properties of conv layers."
        )
    resample_method = args.resample_method
    #从 args 中提取 resample_method 参数值。resample_method 表示在图像处理过程中使用的重采样方法

    color_map = args.color_map
    #从 args 中提取 color_map 参数值。color_map 表示用于处理图像的色彩映射方案
    seed = args.seed
    #从 args 中提取 seed 参数值。seed 用于随机数生成器，以确保结果的可复现性
    batch_size = args.batch_size
    #从 args 中提取 batch_size 参数值
    apple_silicon = args.apple_silicon
    #从 args 中提取 apple_silicon 参数值。apple_silicon 表示是否在 Apple Silicon 设备上运行（如M1或M2芯片）
    if apple_silicon and 0 == batch_size:#如果 apple_silicon 为 True 并且 batch_size 为 0
        batch_size = 1  # set default batchsize

    # -------------------- Preparation --------------------
    # Output directories
    output_dir_color = os.path.join(output_dir, "depth_colored")#创建彩色深度图的输出目录路径
    output_dir_tif = os.path.join(output_dir, "depth_bw")#创建黑白深度图的输出目录路径
    output_dir_npy = os.path.join(output_dir, "depth_npy")#创建深度图 NumPy 数组的输出目录路径
    os.makedirs(output_dir, exist_ok=True)#创建根输出目录
    os.makedirs(output_dir_color, exist_ok=True)#创建彩色深度图输出目录
    os.makedirs(output_dir_tif, exist_ok=True)#创建黑白深度图输出目录
    os.makedirs(output_dir_npy, exist_ok=True)#创建深度图 NumPy 数组输出目录
    logging.info(f"output dir = {output_dir}")#记录输出目录信息

    # -------------------- Device --------------------
    if apple_silicon:
        #如果 apple_silicon 为 True，即当前设备为 Apple Silicon（如M1或M2芯片）
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            device = torch.device("mps:0")
        #检查 PyTorch 后端的 MPS 是否可用且已构建。如果可用，则将设备设置为 "mps:0"，即使用 Apple Silicon 的 GPU
        else:
            device = torch.device("cpu")
            logging.warning("MPS is not available. Running on CPU will be slow.")
            #如果 MPS 不可用或未构建，则将设备设置为 "cpu"
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            #检查 CUDA 是否可用。如果可用，则将设备设置为 "cuda"，即使用 NVIDIA GPU
        else:
            device = torch.device("cpu")
            logging.warning("CUDA is not available. Running on CPU will be slow.")
            #如果 CUDA 不可用，则将设备设置为 "cpu"
    logging.info(f"device = {device}")
    #使用 logging.info 记录当前使用的设备信息，以便调试和追踪

    # -------------------- Data --------------------
    print("input_rgb_dir:",input_rgb_dir)
    rgb_filename_list = glob(os.path.join(input_rgb_dir, "*"))
    #使用 glob 获取 input_rgb_dir 目录中的所有文件路径。
    #os.path.join(input_rgb_dir, "*") 拼接目录路径和通配符 *，匹配该目录下的所有文件
    rgb_filename_list = [
        f for f in rgb_filename_list if os.path.splitext(f)[1].lower() in EXTENSION_LIST
    ]
    #使用列表推导式过滤 rgb_filename_list 中的文件。
    #os.path.splitext(f)[1].lower() 获取文件扩展名并转换为小写，然后检查该扩展名是否在 EXTENSION_LIST 中。
    #只保留扩展名符合条件的文件。
    rgb_filename_list = sorted(rgb_filename_list)
    #对 rgb_filename_list 进行排序，使文件按照字母顺序排列
    n_images = len(rgb_filename_list)
    #计算过滤后文件列表的长度，即符合条件的文件数量
    if n_images > 0:
        logging.info(f"Found {n_images} images")
        #如果 n_images 大于 0，记录找到的图像数量的信息日志
    else:
        logging.error(f"No image found in '{input_rgb_dir}'")
        exit(1)
        #记录错误日志，提示在 input_rgb_dir 目录中没有找到符合条件的图像，并退出程序（exit(1) 表示异常退出）

    # -------------------- Model --------------------
    if half_precision:
        #使用半精度
        dtype = torch.float16
        #dtype 设置为 torch.float16，表示使用16位浮点数
        variant = "fp16"
        #variant 设置为 "fp16"，表示半精度的变体
        logging.info(
            f"Running with half precision ({dtype}), might lead to suboptimal result."
        )
    else:
        dtype = torch.float32
        #如果 half_precision 为 False，将 dtype 设置为 torch.float32，表示使用32位浮点数。
        variant = None
        #将 variant 设置为 None

    pipe: MarigoldPipeline = MarigoldPipeline.from_pretrained(
        checkpoint_path, variant=variant, torch_dtype=dtype
    )
    #使用 MarigoldPipeline.from_pretrained 方法加载预训练模型
    # checkpoint_path 是模型的检查点路径。
    # variant 指定模型的变体（如半精度或全精度）。
    # torch_dtype 指定数据类型（如 torch.float16 或 torch.float32）

    try:
        pipe.enable_xformers_memory_efficient_attention()
        #尝试启用 xFormers 的内存高效注意力机制以节省内存。
    except ImportError:
        pass  # run without xformers
    #如果导入失败（ImportError），则忽略错误，继续运行但不使用 xFormers

    pipe = pipe.to(device)
    #使用 to 方法将模型移动到指定设备
    logging.info(
        f"scale_invariant: {pipe.scale_invariant}, shift_invariant: {pipe.shift_invariant}"
    )#记录模型的 scale_invariant 和 shift_invariant 属性的信息日志

    # Print out config
    logging.info(
        f"Inference settings: checkpoint = `{checkpoint_path}`, "
        #记录模型的检查点路径
        f"with denoise_steps = {denoise_steps or pipe.default_denoising_steps}, "
        #记录去噪步骤的数量
        f"ensemble_size = {ensemble_size}, "
        #记录集合大小，即在推理过程中使用的模型数量
        f"processing resolution = {processing_res or pipe.default_processing_resolution}, "
        #记录处理分辨率
        f"seed = {seed}; "
        #记录用于随机数生成的种子值
        f"color_map = {color_map}."
        #记录颜色映射的设置
    )

    # -------------------- Inference and saving --------------------
    with torch.no_grad():
        #关闭梯度计算。这样做是为了节省内存并提高推理速度，因为在推理阶段不需要梯度计算
        os.makedirs(output_dir, exist_ok=True)
        #确保输出目录存在。如果不存在，则创建它

        for rgb_path in tqdm(rgb_filename_list, desc="Estimating depth", leave=True):
            #使用 tqdm 显示进度条，逐个处理 rgb_filename_list 中的图像文件
            # Read input image
            input_image = Image.open(rgb_path)
            #打开图像文件并读取为 input_image

            # Random number generator
            if seed is None:
                generator = None
            else:
                generator = torch.Generator(device=device)
                generator.manual_seed(seed)
                #如果 seed 为 None，则不使用随机数生成器。
                #否则，创建一个随机数生成器，并使用给定的种子进行初始化

            # Predict depth
            pipe_out = pipe(
                input_image,
                denoising_steps=denoise_steps,
                ensemble_size=ensemble_size,
                processing_res=processing_res,
                match_input_res=match_input_res,
                batch_size=batch_size,
                color_map=color_map,
                show_progress_bar=True,
                resample_method=resample_method,
                generator=generator,
            )

            depth_pred: np.ndarray = pipe_out.depth_np
            depth_colored: Image.Image = pipe_out.depth_colored
            #从 pipe_out 中提取深度预测结果 depth_pred 和上色后的图像 depth_colored

            # Save as npy
            rgb_name_base = os.path.splitext(os.path.basename(rgb_path))[0]
            #os.path.basename(rgb_path) 提取输入文件的基础名称（去掉目录路径）。
            #os.path.splitext(...)[0] 去掉文件的扩展名，得到文件的基本名称
            pred_name_base = rgb_name_base + "_pred"
            #在文件基本名称的基础上添加 _pred 后缀，以生成预测文件的基本名称
            npy_save_path = os.path.join(output_dir_npy, f"{pred_name_base}.npy")
            #使用 os.path.join 将预测文件基本名称和 .npy 扩展名组合在一起，生成保存路径
            if os.path.exists(npy_save_path):
                logging.warning(f"Existing file: '{npy_save_path}' will be overwritten")
                #检查生成的 .npy 文件路径是否已存在。如果存在，记录一条警告信息，表示文件将被覆盖
            np.save(npy_save_path, depth_pred)
            #使用 np.save 函数将深度预测结果 depth_pred 保存为 .npy 文件

            # Save as 16-bit uint png
            depth_to_save = (depth_pred * 65535.0).astype(np.uint16)
            #将深度预测结果 depth_pred 乘以 65535.0（将深度值从 [0, 1] 范围缩放到 [0, 65535] 范围），然后转换为 16 位无符号整数类型
            png_save_path = os.path.join(output_dir_tif, f"{pred_name_base}.png")
            #使用 os.path.join 将预测文件基本名称和 .png 扩展名组合在一起，生成保存路径
            if os.path.exists(png_save_path):
                logging.warning(f"Existing file: '{png_save_path}' will be overwritten")
                #检查生成的 .png 文件路径是否已存在。如果存在，记录一条警告信息，表示文件将被覆盖。
            Image.fromarray(depth_to_save).save(png_save_path, mode="I;16")
            #使用 Image.fromarray 函数将 depth_to_save 转换为图像对象，并以 I;16 模式（16 位无符号整数）保存为 .png 文件。

            # Colorize
            colored_save_path = os.path.join(
                output_dir_color, f"{pred_name_base}_colored.png"
            )#使用 os.path.join 将预测文件基本名称和 _colored.png 后缀组合在一起，生成保存路径
            if os.path.exists(colored_save_path):
                logging.warning(
                    f"Existing file: '{colored_save_path}' will be overwritten"
                )#检查生成的上色后的 .png 文件路径是否已存在。如果存在，记录一条警告信息，表示文件将被覆盖
            depth_colored.save(colored_save_path)
            # 使用 depth_colored.save 将上色后的深度图保存为 .png 文件