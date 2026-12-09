"""
BT.2020 HDR video frame extraction tool.

Features:
1. Extract raw YUV frames from video with ffmpeg
2. Convert YUV (NV12/NV21/YU12/YV12) to BT.2020 RGB (conversion lives in bt2020_utils.py)
3. Save frames as 16-bit PNG images
"""
import os
import shutil
import subprocess
import json
import natsort
from pathlib import Path
from typing import Tuple, List, Optional

import numpy as np
import cv2

from bt2020_utils import load_yuv_file, yuv2rgb


def get_ffmpeg_path() -> Optional[str]:
    """Locate ffmpeg in the system PATH; return None if not found."""
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        print("警告: 在系统 PATH 中未找到 ffmpeg，请确保已安装并配置环境变量")
        return None
    print(f"找到 ffmpeg 路径: {ffmpeg_path}")
    return os.path.dirname(ffmpeg_path)


def video_info_get(video_path: str) -> Tuple[str, float]:
    """
    Read video metadata (dimensions, color primaries, YUV pixel format,
    rotation angle) with ffprobe.

    Returns:
        info: metadata string "primaries-pix_fmt-range-width-height";
              width/height are swapped for 90°/270° rotated videos
        duration: total duration in seconds
    """
    ffmpeg_root = get_ffmpeg_path()
    ffprobe_path = os.path.join(ffmpeg_root, "ffprobe")

    cmd = [
        ffprobe_path, "-v", "quiet", "-show_entries",
        "stream=width,height,color_range,color_primaries,pix_fmt:stream_tags=rotate:stream_side_data=rotation:format=duration",
        "-of", "json", video_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    info_json = json.loads(result.stdout)

    streams = info_json.get("streams", [])
    stream_info = streams[0] if len(streams) > 0 else {}
    format_info = info_json.get("format", {})

    color_primaries = stream_info.get("color_primaries", "未知")
    width = stream_info.get("width", "未知")
    height = stream_info.get("height", "未知")
    color_range = stream_info.get("color_range", "未知")
    pix_fmt = stream_info.get("pix_fmt", "未知")
    duration = float(format_info.get("duration", 0))

    # Read rotation metadata (two possible locations)
    rotation = stream_info.get("tags", {}).get("rotate")
    if rotation is None:
        side_data_list = stream_info.get("side_data_list", [])
        for side_data in side_data_list:
            if "rotation" in side_data:
                rotation = str(int(side_data["rotation"]))
                break
    print(f"视频旋转角度: {rotation}")

    # Use '-' as separator instead of '|': '|' is illegal in Windows file names
    if rotation in ["270", "90"]:
        info = f"{color_primaries}-{pix_fmt}-{color_range}-{height}-{width}"
    else:
        info = f"{color_primaries}-{pix_fmt}-{color_range}-{width}-{height}"
    return info, duration


def get_file_list(dir_path: str, ext: Optional[str] = None, walk: bool = False, video: bool = False) -> List[str]:
    """
    List files in a directory.

    Args:
        dir_path: root directory (or a single file path)
        ext: extension filter
        walk: recurse into subdirectories
        video: when no ext is given, collect video files instead of images
    Returns:
        list of file paths
    """
    file_list = []
    if walk:
        for root, _, files in os.walk(dir_path):
            for file in files:
                full_path = os.path.join(root, file)
                if ext is None:
                    file_list.append(full_path)
                elif file.endswith(ext):
                    file_list.append(full_path)
    elif os.path.isdir(dir_path):
        for item in os.listdir(dir_path):
            item_full = os.path.join(dir_path, item)
            if os.path.isfile(item_full):
                ext_low = os.path.splitext(item)[1].lower()
                if ext is None:
                    if not video and ext_low in ['.jpg', '.jpeg', '.png', '.bmp', '.yuv', '.tiff']:
                        file_list.append(item_full)
                    elif video and ext_low in ['.mp4', '.mov']:
                        file_list.append(item_full)
                elif ext_low == ext:
                    file_list.append(item_full)
    else:
        file_list.append(dir_path)
    return file_list


def save_rgb_16bit_png(img: np.ndarray, filepath: str):
    """
    Save an RGB image as a 16-bit PNG.

    Args:
        img: float array in [0, 1], shape (H, W, 3)
    """
    print(img.shape)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("输入图像必须是 RGB 格式，形状为 (H, W, 3)")
    img = np.clip(img, 0, 1)
    img_16 = (img * 65535).astype(np.uint16)
    # OpenCV writes PNG in BGR channel order
    img_bgr_16 = cv2.cvtColor(img_16, cv2.COLOR_RGB2BGR)
    cv2.imwrite(filepath, img_bgr_16)


def extract_frame(input_file: str, yuv: bool = False, seconds: Optional[List[float]] = None) -> str:
    """
    Extract frames from a video into raw YUV files.

    Args:
        input_file: video file path
        yuv: True to save .yuv, False to save png
        seconds: list of timestamps to extract; None picks the mid-point frame
    Returns:
        output folder path
    """
    output_root = os.path.join(input_file[:-4], 'frame')
    shutil.rmtree(output_root, ignore_errors=True)
    os.makedirs(output_root, exist_ok=True)

    video_list = natsort.natsorted(get_file_list(input_file, video=True))
    ffmpeg_root = get_ffmpeg_path()
    ffmpeg_bin = os.path.join(ffmpeg_root, 'ffmpeg')
    ext = '.yuv' if yuv else '.png'
    file_num = len(video_list)
    print("待处理视频列表：", video_list)

    for idx in range(len(video_list)):
        video_path = video_list[idx]
        name_no_ext, _ = os.path.splitext(os.path.basename(video_path))
        info, duration = video_info_get(video_path)

        if seconds is None:
            sec = int(min(5., duration / 2))
            cmd = [
                ffmpeg_bin, '-v', 'quiet', '-y', '-noautorotate',
                '-ss', f'00:00:{sec}',
                '-i', video_path, '-vframes', '1',
                f"{output_root}/{name_no_ext}_{sec}_{info}{ext}"
            ]
            subprocess.run(cmd)
        else:
            for sec in seconds:
                sec_clamped = int(min(sec, duration))
                hh = sec_clamped // 3600
                mm = (sec_clamped % 3600) // 60
                ss = sec_clamped % 60
                cmd = [
                    ffmpeg_bin, '-v', 'quiet', '-y', '-noautorotate',
                    '-ss', f'{hh:02d}:{mm:02d}:{ss:02d}',
                    '-i', video_path, '-vframes', '1',
                    f"{output_root}/{name_no_ext}_{sec_clamped}_{info}{ext}"
                ]
                subprocess.run(cmd)
        print(f"video to frame ...... [{idx + 1}/{file_num}]")
    return output_root


def open_yuv2rgb(yuv_file: str, yuv_format: str = 'YU12') -> np.ndarray:
    """
    Load a YUV file and convert it to RGB.

    Args:
        yuv_file: path whose file name embeds metadata:
                  xxx_primaries-pix_fmt-range-width-height.yuv
        yuv_format: YUV storage layout: YU12/YV12/NV12/NV21
    Returns:
        RGB float array in [0, 1]
    """
    compress_format, is_fullrange, width, height = '420', False, 1920, 1080
    try:
        fields = os.path.basename(yuv_file)[:-4].split('_')[-1].split('-')
        compress_format = fields[1][3:6]   # 'yuv420p10le'/'yuv420' -> '420'
        is_fullrange = (fields[2] == 'pc')
        width, height = int(fields[3]), int(fields[4])
    except (IndexError, ValueError):
        print(f"警告: 文件名缺少完整元信息(色域-像素格式-范围-宽-高)，"
              f"使用默认参数 420/tv/{width}x{height}: {os.path.basename(yuv_file)}")
    Y, U, V = load_yuv_file(yuv_file, compress_format, yuv_format, width, height)
    rgb = yuv2rgb(Y, U, V, full_range_flag=is_fullrange)
    return rgb


def bt2020_video_to_rgb(video_path: str, output_dir: str, yuv_format: str = 'YU12', seconds: Optional[List[float]] = None) -> List[str]:
    """
    Full pipeline: BT.2020 video -> raw YUV frames -> RGB -> 16-bit PNG.

    Args:
        video_path: input video path
        output_dir: directory for output RGB images
        yuv_format: YUV storage layout
        seconds: list of timestamps to extract
    Returns:
        list of saved image paths
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"步骤1: 从视频 {video_path} 中提取YUV帧...")
    yuv_dir = extract_frame(video_path, yuv=True, seconds=seconds)

    yuv_files = natsort.natsorted([f for f in os.listdir(yuv_dir) if f.endswith('.yuv')])
    rgb_paths = []

    for yuv_filename in yuv_files:
        yuv_fullpath = os.path.join(yuv_dir, yuv_filename)
        print(f"步骤2: 转换 {yuv_filename} 为RGB ...")
        rgb = open_yuv2rgb(yuv_fullpath, yuv_format=yuv_format)

        rgb_filename = os.path.splitext(yuv_filename)[0] + '.png'
        rgb_save_path = os.path.join(output_dir, rgb_filename)
        save_rgb_16bit_png(rgb, rgb_save_path)
        rgb_paths.append(rgb_save_path)

    print(f"\n处理完成! 共处理 {len(rgb_paths)} 帧, RGB图像保存到: {output_dir}")
    return rgb_paths


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='从 BT.2020 HDR视频中提取帧并转换为 RGB PNG')
    parser.add_argument("--video", type=str, required=True, help='输入视频文件路径')
    parser.add_argument("--output-dir", type=str, default=None, help='输出图片目录')
    parser.add_argument("--num-frames", type=int, default=1, help='要抽取的帧数量（默认1）')
    parser.add_argument("--start-second", type=float, default=0, help='从第几秒开始抽帧')
    parser.add_argument("--interval", type=float, default=1.0, help='抽帧间隔秒数')
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"错误: 视频文件不存在 {video_path}")
        exit(1)

    # Output directory logic
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    else:
        video_name = video_path.stem
        output_dir = video_path.parent / video_name / "hdr_frames"

    seconds_list = [args.start_second + i * args.interval for i in range(args.num_frames)]
    print(f"将提取以下时间点的帧: {seconds_list}")

    rgb_result_paths = bt2020_video_to_rgb(
        video_path=str(video_path),
        output_dir=str(output_dir),
        seconds=seconds_list
    )
    print("生成图片路径列表：")
    for p in rgb_result_paths:
        print(f" - {p}")
