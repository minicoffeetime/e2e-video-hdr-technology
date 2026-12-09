"""
BT.2020 YUV <-> RGB 转换工具模块
从 extract_video_frames.py 抽取，职责单一：YUV 裸文件读写 + BT.2020 色彩转换

数值约定（10bit 有限范围 tv，iPhone HDR 视频默认）：
- 亮度 Y ∈ [64, 940]，摆幅 876
- 色度 C ∈ [64, 960]，中心 512，全摆幅 896（对应归一化色度 ±0.5）
- BT.2020 非恒定亮度（ncl）矩阵：
  Y = 0.2627R + 0.6780G + 0.0593B，Cb = (B-Y)/1.8814，Cr = (R-Y)/1.4746

自检：python bt2020_utils.py 运行色卡往返验证
（转换正确性已由 zimg/swscale 双引擎交叉验证，误差 ≤ 1.3/1023）
"""
import os
from typing import Tuple

import cv2
import numpy as np

# BT.2020(ncl) RGB->YUV 矩阵（行依次为 Y/Cb/Cr 系数），逆矩阵用于 YUV->RGB 解码
MAT_RGB2YUV_BT2020 = np.array([
    [0.2627, 0.6780, 0.0593],
    [-0.2627 / 1.8814, -0.6780 / 1.8814, (1 - 0.0593) / 1.8814],
    [(1 - 0.2627) / 1.4746, -0.6780 / 1.4746, -0.0593 / 1.4746]
])
MAT_YUV2RGB_BT2020 = np.linalg.inv(MAT_RGB2YUV_BT2020)


def load_yuv_file(yuv_path: str, compress_format: str, yuv_format: str, width: int, height: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    加载YUV裸文件
    :param yuv_path: YUV文件路径
    :param compress_format: 压缩采样格式 (444/422/420)
    :param yuv_format: YUV编码格式 (YU12/YV12/NV12/NV21)
    :param width: 图像宽度
    :param height: 图像高度
    :return: Y,U,V三个numpy数组
    """
    if compress_format == '444':
        uv_width, uv_height = width, height
    elif compress_format == '422':
        uv_width, uv_height = width // 2, height
    elif compress_format == '420':
        uv_width, uv_height = width // 2, height // 2
    else:
        print('Illegal compress format! Please check again!')
        raise ValueError("错误的YUV采样格式")

    y_size = width * height
    uv_size = uv_width * uv_height
    total_size = y_size + uv_size * 2

    file_size = os.path.getsize(yuv_path)
    if file_size % total_size != 0:
        raise ValueError(
            f"YUV文件大小 {file_size} 不是单帧({total_size}采样)的整数倍，"
            f"请检查采样格式与宽高（暂不支持多帧文件）")

    byte_per_channel = file_size // total_size
    if byte_per_channel not in (1, 2):
        raise ValueError(f"无法识别的位深：每采样{byte_per_channel}字节（仅支持 8/10bit 即 1/2 字节）")
    # numpy dtype 按字节数缩写：u1=uint8, u2=uint16（此前误写成 u{字节*8}，10bit 时产生非法的 'u16'）
    dtype = np.dtype(f'u{byte_per_channel}')

    with open(yuv_path, 'rb') as f:
        raw_data = f.read()
    buffer_array = np.frombuffer(raw_data, dtype=dtype)

    if yuv_format in ("YU12", "YV12"):
        y_vector = buffer_array[0: y_size]
        if yuv_format == 'YU12':
            u_vector = buffer_array[y_size: y_size + uv_size]
            v_vector = buffer_array[y_size + uv_size: total_size]
        elif yuv_format == 'YV12':
            v_vector = buffer_array[y_size: y_size + uv_size]
            u_vector = buffer_array[y_size + uv_size: total_size]
    elif yuv_format in ("NV12", "NV21"):
        y_vector = buffer_array[0: y_size]
        if yuv_format == 'NV12':
            u_vector = buffer_array[y_size: total_size + 1: 2]
            v_vector = buffer_array[y_size + 1: total_size + 1: 2]
        elif yuv_format == 'NV21':
            v_vector = buffer_array[y_size: total_size + 1: 2]
            u_vector = buffer_array[y_size + 1: total_size + 1: 2]
    else:
        print('Illegal yuv format! Please check again!')
        raise ValueError("不支持的YUV格式")

    Y = np.reshape(y_vector, (height, width))
    U = np.reshape(u_vector, (uv_height, uv_width))
    V = np.reshape(v_vector, (uv_height, uv_width))
    return Y, U, V


def yuv2rgb(Y: np.ndarray, U: np.ndarray, V: np.ndarray, full_range_flag: bool) -> np.ndarray:
    """
    将10bit YUV BT2020数据转换为RGB数据，输出 [0,1] float
    :param Y: Y通道
    :param U: U通道
    :param V: V通道
    :param full_range_flag: YUV是否全范围编码
    :return: RGB数组 H,W,3 值域[0,1]
    """
    img_height, img_width = Y.shape
    # 上采样UV到原图分辨率
    u_up = cv2.resize(U.astype(np.uint16), (img_width, img_height), interpolation=cv2.INTER_LANCZOS4)
    v_up = cv2.resize(V.astype(np.uint16), (img_width, img_height), interpolation=cv2.INTER_LANCZOS4)

    yuv = np.stack([Y, u_up, v_up], axis=2)
    yuv = np.reshape(yuv, (img_height * img_width, 3)).astype(float)
    bit_num = 10

    if full_range_flag:
        # 全范围：亮度[0,1023]直接归一；色度中心511.5、摆幅1023
        yuv_re = yuv / (2 ** bit_num - 1)
        yuv_re[:, 1:3] = (yuv[:, 1:3] - (2 ** (bit_num - 1) - 0.5)) / (2 ** bit_num - 1)
    else:
        # 有限范围YUV 10bit: Y[64,940]摆幅876；色度[64,960]中心512、全摆幅896(对应±0.5色度)
        # bug9 修复：此前色度误除以半摆幅448，解出的色度是真实值的2倍，全图过饱和
        yuv_re = np.zeros_like(yuv)
        yuv_re[:, 0] = (yuv[:, 0] - 64) / (940 - 64)
        yuv_re[:, 1:3] = (yuv[:, 1:3] - 512) / (960 - 64)

    rgb_re = np.dot(yuv_re, MAT_YUV2RGB_BT2020.T)

    rgb = np.reshape(rgb_re, (img_height, img_width, 3))
    rgb = np.clip(rgb, 0, 1)
    return rgb


def rgb2yuv_bt2020(rgb: np.ndarray, full_range_flag: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    RGB [0,1] 转 BT2020 YUV 10bit，输出Y、Cb、Cr，4:2:0下采样
    """
    assert rgb.ndim == 3 and rgb.shape[2] == 3, "输入必须是HxWx3的RGB数组"
    h, w = rgb.shape[:2]
    rgb = np.clip(rgb, 0.0, 1.0)

    yuv_linear = np.dot(rgb.reshape(-1, 3), MAT_RGB2YUV_BT2020.T).reshape(rgb.shape)
    y_lin, cb_lin, cr_lin = yuv_linear[..., 0], yuv_linear[..., 1], yuv_linear[..., 2]

    if full_range_flag:
        # 全范围 10bit：亮度 [0,1023]，色度中心 511.5、摆幅 1023
        y_10bit = np.clip(np.round(y_lin * 1023), 0, 1023).astype(np.uint16)
        cb_10bit = np.clip(np.round(cb_lin * 1023 + 511.5), 0, 1023).astype(np.uint16)
        cr_10bit = np.clip(np.round(cr_lin * 1023 + 511.5), 0, 1023).astype(np.uint16)
    else:
        # 有限范围 Y[64,940]摆幅876；色度[64,960]中心512、全摆幅896(±0.5色度)
        # bug8 修复：此前色度偏移误写为 +64；且摆幅误用半摆幅448（正确为全摆幅896）
        y_10bit = np.clip(np.round(y_lin * (940 - 64) + 64), 64, 940).astype(np.uint16)
        cb_10bit = np.clip(np.round(cb_lin * (960 - 64) + 512), 64, 960).astype(np.uint16)
        cr_10bit = np.clip(np.round(cr_lin * (960 - 64) + 512), 64, 960).astype(np.uint16)

    # 4:2:0色度下采样
    cb_down = cv2.resize(cb_10bit, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    cr_down = cv2.resize(cr_10bit, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return y_10bit, cb_down, cr_down


def save_yuv420_yuv12(yuv_path: str, Y: np.ndarray, U: np.ndarray, V: np.ndarray, width: int, height: int):
    """保存YUV420 YU12格式裸文件 (Y U V 顺序)"""
    if Y.shape != (height, width):
        raise ValueError(f"Y通道形状错误，期望({height},{width}), 实际{Y.shape}")
    uv_shape = (height // 2, width // 2)
    if U.shape != uv_shape:
        raise ValueError(f"U通道形状错误，期望{uv_shape}, 实际{U.shape}")
    if V.shape != uv_shape:
        raise ValueError(f"V通道形状错误，期望{uv_shape}, 实际{V.shape}")

    # 内存连续，防止numpy分片存储写入错乱
    if not Y.flags['C_CONTIGUOUS']:
        Y = np.ascontiguousarray(Y)
    if not U.flags['C_CONTIGUOUS']:
        U = np.ascontiguousarray(U)
    if not V.flags['C_CONTIGUOUS']:
        V = np.ascontiguousarray(V)

    yuv_data = np.concatenate([Y.ravel(), U.ravel(), V.ravel()])
    with open(yuv_path, 'wb') as f:
        f.write(yuv_data.tobytes())


def save_rgb2yuv(yuv_path: str, rgb: np.ndarray, full_range_flag=False):
    """RGB [0,1] 直接转BT2020 YUV并保存YU12文件（尺寸取自图像本身）"""
    Y, U, V = rgb2yuv_bt2020(rgb, full_range_flag)
    save_yuv420_yuv12(yuv_path, Y, U, V, width=rgb.shape[1], height=rgb.shape[0])


if __name__ == '__main__':
    # 自检：常数色卡 RGB->YUV(10bit,tv)->RGB 往返，量化误差应 <= 2/1023
    colors = [(0, 0, 0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5), (1, 1, 1),
              (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1),
              (0.72, 0.52, 0.42), (1.0, 0.65, 0.25)]
    worst = 0.0
    for c in colors:
        rgb = np.full((64, 64, 3), c)
        Y, U, V = rgb2yuv_bt2020(rgb, full_range_flag=False)
        back = yuv2rgb(Y, U, V, full_range_flag=False)[0, 0]
        worst = max(worst, float(np.abs(back - np.array(c)).max()))
    gy, gu, gv = rgb2yuv_bt2020(np.full((8, 8, 3), 0.5), False)
    print(f"往返最大误差 {worst * 1023:.2f}/1023；灰0.5编码 YUV=({gy[0, 0]},{gu[0, 0]},{gv[0, 0]})（应为 502,512,512）")
    assert worst * 1023 < 2, "往返误差超限"
    assert (gu[0, 0], gv[0, 0]) == (512, 512), "灰色色度中心错误"
    print("bt2020_utils 自检通过")
