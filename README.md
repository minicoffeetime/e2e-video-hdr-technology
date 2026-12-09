# 为什么视频不直接存 RGB？——YUV 解码全链路

一篇讲透 YUV 的技术文章及其配套代码：从色度采样（4:2:0 从哪来）、量化范围
（limited/full 的由来）、BT.2020 矩阵，到 iPhone HDR 视频解码成 RGB 图像的
完整五步链路——含 6 个真实踩坑记录与逐字节分析。

- **文章正文**：[YUV_RGB_CONVERSION.md](YUV_RGB_CONVERSION.md)（GitHub 直接渲染，配图齐全）
- **公式速查**：[YUV_FORMULAS_FULL.md](YUV_FORMULAS_FULL.md)（BT.709 / BT.2020 四方向完整公式，limited/full × 编解码，8bit/10bit 全常数）

## 仓库内容

```
├── YUV_RGB_CONVERSION.md      # 文章正文
├── YUV_FORMULAS_FULL.md       # 公式速查（配套阅读）
├── images/                    # 文章配图（5 张示意图 + 2 张实拍对比）
├── bt2020_utils.py            # BT.2020 YUV↔RGB 转换模块（自带色卡自检）
└── extract_video_frames.py    # HDR 视频抽帧：ffprobe → ffmpeg → YUV → RGB → 16bit PNG
```

## 快速开始

依赖：Python 3.10+，`ffmpeg` / `ffprobe` 在 PATH 中。

```bash
pip install numpy opencv-python natsort

# ① 色卡自检：验证 BT.2020 YUV↔RGB 转换正确性（无外部素材，直接跑）
python bt2020_utils.py

# ② HDR 视频抽帧：iPhone HLG 视频 → 10bit YUV 裸帧 → 16bit RGB PNG
python extract_video_frames.py --video IMG_5534.MOV --output-dir IMG_5534 \
    --num-frames 3 --start-second 2 --interval 4
```

## 可靠性

- 合成 16 色卡对照数学真值：解码误差 ≤ 1.3/1023（量化极限内）
- zimg / swscale 双引擎交叉验证：编码逐码一致
- 真实素材实测：iPhone HLG 竖拍视频（10bit 4:2:0，带旋转元数据）全链路跑通

## License

待定（计划 MIT）。
