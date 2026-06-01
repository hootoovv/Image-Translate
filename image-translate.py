#!/usr/bin/env python3
"""
图片文字识别翻译重绘工具 - 段落级翻译优化版

核心改进：
  1. 使用 PPStructureV3 进行文档布局识别，自动检测段落、标题等结构
  2. 段落级翻译：整段文字一起翻译，保留上下文语义连贯性
  3. 段落级绘制：整段区域统一填充背景色和绘制译文
  4. 启发式段落聚合：作为 fallback，当布局识别不可用时按空间关系聚合行
  5. 目录级批处理：传入目录自动遍历所有图片（含子目录），保持目录结构

使用方式：
  python image-translate.py <输入目录>                         # 原址备份(org_前缀)后替换
  python image-translate.py <输入目录> -o <输出目录>            # 输出到另一目录，保留子目录结构
  python image-translate.py <输入目录> -o <同目录>              # 等同于原址备份替换
  python image-translate.py --mode paragraph <输入目录>         # 启发式段落聚合模式
  python image-translate.py --mode line <输入目录>              # 原始行级翻译模式

输出规则：
  - 不指定 -o：在原目录中，原文件重命名加 org_ 前缀，翻译后文件用原文件名
  - 指定 -o 且不同于输入目录：在输出目录下复制输入目录的子目录结构，
    不加 org_ 前缀，翻译后文件直接用原文件名
  - 指定 -o 且与输入目录相同：等同于不指定 -o 的行为
"""

import os
import sys
import re
import json
import shutil
import traceback
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from dotenv import load_dotenv
from openai import OpenAI
from paddleocr import PaddleOCR

# 支持的图片扩展名
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}

load_dotenv()

# ─────────────────── 配置 ───────────────────

# 中文字体路径（按优先级排列）
CHINESE_FONT_PATHS = [
    "/usr/share/fonts/truetype/chinese/NotoSansSC[wght].ttf",
    "/usr/share/fonts/truetype/noto-serif-sc/NotoSerifSC-Regular.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/lxgw-wenkai/LXGWWenKai-Regular.ttf",
    "/System/Library/Fonts/PingFang.ttc",               # macOS
    "C:/Windows/Fonts/simhei.ttf",                      # Windows
    "C:/Windows/Fonts/msyh.ttc"
]

# 最小文字区域面积（像素），过滤噪点
MIN_REGION_AREA = 100

# OCR置信度阈值
CONFIDENCE_THRESHOLD = 0.5

# 翻译批处理大小（每批翻译的段落数）
TRANSLATE_BATCH_SIZE = 15

# LLM API 请求超时（秒），推理模型需要较长超时
LLM_TIMEOUT = 600

# ─── 段落聚合参数（启发式模式） ───
# 最大垂直间距（与平均字体高度的比值），小于此值则合并为同一段落
PARAGRAPH_GAP_RATIO = 2.0
# 最小水平重叠比例，大于此值才考虑合并
PARAGRAPH_OVERLAP_RATIO = 0.3
# 最小字体高度相似比，大于此值才考虑合并
PARAGRAPH_HEIGHT_RATIO = 0.6

# ─── 布局识别需要翻译的文本类型标签 ───
TRANSLATABLE_LABELS = {
    "text", "content", "abstract", "reference", "reference_content",
    "doc_title", "paragraph_title", "figure_table_chart_title",
    "footnote", "aside_text", "algorithm", "number",
}

# 不翻译的标签（图片、表格、公式等由专门模块处理）
SKIP_LABELS = {"image", "table", "chart", "seal", "formula", "formula_number"}

# 标题类标签（翻译时保持简洁风格）
TITLE_LABELS = {"doc_title", "paragraph_title", "figure_table_chart_title"}


# ─────────────────── Unicode 路径安全读写（Windows 兼容） ───────────────────

def cv_imread(image_path):
    """
    使用 numpy + cv2.imdecode 读取图片，支持 Unicode 路径（Windows 中文路径兼容）

    Windows 上 cv2.imread() 无法处理含中文的路径，会因编码问题导致读取失败。
    此函数通过 numpy.fromfile 读取原始字节，再用 cv2.imdecode 解码，
    完美绕过 Windows 路径编码限制。
    """
    # numpy.fromfile 能正确处理 Unicode 路径
    try:
        buf = np.fromfile(str(image_path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"  [错误] 读取图片失败 (cv_imread): {image_path}, 错误: {e}")
        return None


def cv_imwrite(image_path, img, ext=None):
    """
    使用 cv2.imencode + numpy.tofile 写入图片，支持 Unicode 路径（Windows 中文路径兼容）

    参数:
      image_path: 输出路径 (str 或 Path)
      img: OpenCV 图像 (BGR 格式)
      ext: 文件扩展名，如 '.png', '.jpg'；若不指定则从路径推断
    """
    image_path = Path(image_path)
    if ext is None:
        ext = image_path.suffix
    if not ext.startswith('.'):
        ext = '.' + ext

    # 确保输出目录存在
    image_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        success, buf = cv2.imencode(ext, img)
        if success:
            buf.tofile(str(image_path))
            return True
        else:
            print(f"  [错误] 编码图片失败 (cv_imwrite): {image_path}")
            return False
    except Exception as e:
        print(f"  [错误] 写入图片失败 (cv_imwrite): {image_path}, 错误: {e}")
        return False


def pil_imread(image_path):
    """
    使用 PIL 读取图片，支持 Unicode 路径

    PIL (Pillow) 通常能较好地处理 Unicode 路径，但在某些 Windows 环境
    下仍可能出问题。此函数提供安全的 fallback：先尝试直接打开，
    失败则通过 OpenCV 读取后转换。
    """
    image_path = Path(image_path)
    try:
        return Image.open(str(image_path)).convert("RGB")
    except Exception:
        # fallback: 通过 OpenCV Unicode 安全方式读取，再转 PIL
        img_cv = cv_imread(image_path)
        if img_cv is not None:
            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            return Image.fromarray(img_rgb)
        raise


def pil_imwrite(image_path, pil_img, fmt=None, **save_kwargs):
    """
    使用 PIL 保存图片，支持 Unicode 路径

    参数:
      image_path: 输出路径 (str 或 Path)
      pil_img: PIL Image 对象
      fmt: 保存格式，如 'PNG', 'JPEG'；若不指定则从路径推断
      save_kwargs: 传递给 PIL save() 的额外参数
    """
    image_path = Path(image_path)
    # 确保输出目录存在
    image_path.parent.mkdir(parents=True, exist_ok=True)

    if fmt is None:
        ext = image_path.suffix.lower().lstrip('.')
        if ext == 'jpg':
            ext = 'jpeg'
        fmt = ext.upper()

    try:
        pil_img.save(str(image_path), format=fmt, **save_kwargs)
        return True
    except Exception:
        # fallback: 通过 OpenCV Unicode 安全方式写入
        img_rgb = np.array(pil_img)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        return cv_imwrite(image_path, img_bgr, ext=image_path.suffix)


# ─────────────────── 工具函数 ───────────────────

def find_chinese_font():
    """查找可用的中文字体"""
    for path in CHINESE_FONT_PATHS:
        if os.path.exists(path):
            print(f"  [字体] 使用中文字体: {path}")
            return path
    raise FileNotFoundError("未找到可用的中文字体文件")


def load_env_config():
    """加载.env文件中的LLM API配置"""
    load_dotenv()
    config = {
        "api_key": os.getenv("LLM_API_KEY", ""),
        "base_url": os.getenv("LLM_BASE_URL", ""),
        "model": os.getenv("LLM_MODEL", ""),
    }
    if not config["api_key"] or not config["base_url"]:
        raise ValueError(".env文件中缺少必要的LLM API配置。")
    print(f"  [配置] API Base URL: {config['base_url']}")
    print(f"  [配置] Model: {config['model']}")
    return config


# ─────────────────── OCR 识别 ───────────────────

def init_ocr():
    """初始化PaddleOCR（3.6版本API）"""
    print("[1] 初始化 PaddleOCR (英文模式)...")
    ocr = PaddleOCR(
        lang='en',
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    return ocr


def run_ocr(ocr, image_path):
    """
    运行OCR识别，返回文字区域列表
    PaddleOCR 3.6 使用 predict() 方法，返回 OCRResult 字典
    """
    print(f"  [OCR] 识别图片: {image_path}")

    result_list = list(ocr.predict(image_path))
    if not result_list:
        print("  [OCR] 未获取到结果")
        return []

    r = result_list[0]
    rec_texts = r.get('rec_texts', [])
    rec_scores = r.get('rec_scores', [])
    rec_polys = r.get('rec_polys', [])

    regions = []
    for i in range(len(rec_texts)):
        text = rec_texts[i]
        conf = rec_scores[i]
        poly = rec_polys[i]

        if conf < CONFIDENCE_THRESHOLD:
            continue
        if len(text.strip()) < 1:
            continue

        # poly 是 numpy 数组 shape (N, 2)，计算外接矩形
        xs = poly[:, 0]
        ys = poly[:, 1]
        x_min, x_max = int(min(xs)), int(max(xs))
        y_min, y_max = int(min(ys)), int(max(ys))

        # 计算区域面积，过滤太小的区域
        area = (x_max - x_min) * (y_max - y_min)
        if area < MIN_REGION_AREA:
            continue

        # 计算字体高度
        font_height = y_max - y_min

        regions.append({
            "text": text,
            "confidence": float(conf),
            "poly": poly,
            "font_height": font_height,
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
        })

    print(f"  [OCR] 识别到 {len(regions)} 个文字区域")
    for i, reg in enumerate(regions):
        print(f"    区域{i}: '{reg['text'][:60]}' @ ({reg['x_min']},{reg['y_min']})-({reg['x_max']},{reg['y_max']}) h={reg['font_height']}")

    return regions


# ─────────────────── PPStructureV3 布局识别 ───────────────────

def init_structure_pipeline():
    """
    初始化 PPStructureV3 文档结构分析管线
    仅启用布局检测 + OCR，禁用表格/公式/印章/图表识别以加速
    """
    print("[1] 初始化 PPStructureV3 (布局识别模式)...")
    try:
        from paddleocr import PPStructureV3
        pipeline = PPStructureV3(
            lang='en',
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            use_seal_recognition=False,
            use_table_recognition=False,
            use_formula_recognition=False,
            use_chart_recognition=False,
            use_region_detection=True,
        )
        print("  [布局] PPStructureV3 初始化成功")
        return pipeline
    except Exception as e:
        print(f"  [布局] PPStructureV3 初始化失败: {e}")
        print("  [布局] 将回退到启发式段落聚合模式")
        return None


def run_structure_analysis(pipeline, image_path, ocr_regions):
    """
    运行 PPStructureV3 进行布局识别，提取段落块

    返回段落列表，每个段落包含：
      - label: 布局标签 (text, doc_title, paragraph_title 等)
      - bbox: [x1, y1, x2, y2] 段落边界框
      - text: 段落完整文本
      - child_lines: 属于该段落的OCR行（含poly信息，用于精确填充）
      - font_height: 平均字体高度
      - x_min/y_min/x_max/y_max: 边界框坐标
    """
    print(f"  [布局] 分析图片布局: {image_path}")

    try:
        result_list = list(pipeline.predict(image_path))
    except Exception as e:
        print(f"  [布局] 布局识别失败: {e}")
        return []

    if not result_list:
        print("  [布局] 未获取到结果")
        return []

    result = result_list[0]
    parsing_res_list = result.get("parsing_res_list", [])

    if not parsing_res_list:
        print("  [布局] 未检测到布局块")
        return []

    paragraphs = []

    for block in parsing_res_list:
        label = getattr(block, 'label', 'text')
        content = getattr(block, 'content', '').strip()
        bbox = getattr(block, 'bbox', [0, 0, 0, 0])

        # 跳过无内容或非文本类型
        if not content or label in SKIP_LABELS:
            continue

        x1, y1, x2, y2 = bbox
        if x2 - x1 < 5 or y2 - y1 < 5:
            continue

        # 将 OCR 行匹配到该布局块（通过中心点落在bbox内判断）
        child_lines = _match_ocr_lines_to_block(ocr_regions, bbox)

        # 计算平均字体高度
        if child_lines:
            avg_font_height = int(np.mean([r["font_height"] for r in child_lines]))
        else:
            # 如果没有匹配到OCR行，用bbox高度和行数估算
            num_lines = getattr(block, 'num_of_lines', 1) or 1
            avg_font_height = max(10, int((y2 - y1) / num_lines * 0.75))

        # 使用布局块的content作为段落文本
        # 清理content中的多余换行（PPStructureV3可能在行间插入\n）
        paragraph_text = content

        paragraph = {
            "label": label,
            "bbox": list(map(int, bbox)),
            "text": paragraph_text,
            "child_lines": child_lines,
            "font_height": avg_font_height,
            "x_min": int(x1),
            "y_min": int(y1),
            "x_max": int(x2),
            "y_max": int(y2),
        }
        paragraphs.append(paragraph)

    print(f"  [布局] 检测到 {len(paragraphs)} 个文本段落")
    for i, para in enumerate(paragraphs):
        print(f"    段落{i}: [{para['label']}] '{para['text'][:60]}...' @ ({para['x_min']},{para['y_min']})-({para['x_max']},{para['y_max']}) lines={len(para['child_lines'])}")

    return paragraphs


def _match_ocr_lines_to_block(ocr_regions, bbox):
    """将OCR行匹配到布局块：判断OCR行的中心点是否落在布局块的bbox内"""
    bx1, by1, bx2, by2 = bbox
    matched = []
    for region in ocr_regions:
        cx = (region["x_min"] + region["x_max"]) / 2
        cy = (region["y_min"] + region["y_max"]) / 2
        if bx1 <= cx <= bx2 and by1 <= cy <= by2:
            matched.append(region)
    # 按 y 坐标排序，同 y 按 x 排序
    matched.sort(key=lambda r: (r["y_min"], r["x_min"]))
    return matched


# ─────────────────── 启发式段落聚合 ───────────────────

def group_regions_into_paragraphs(regions):
    """
    将OCR识别的独立文字行，按空间关系聚合成段落

    聚合标准（参考MinerU/PaddleOCR布局分析思路）：
      1. 垂直间距：相邻行的垂直间距 < PARAGRAPH_GAP_RATIO × 平均字体高度
      2. 水平对齐：相邻行的水平重叠比例 > PARAGRAPH_OVERLAP_RATIO
      3. 字体一致：相邻行的字体高度比 > PARAGRAPH_HEIGHT_RATIO

    算法流程：
      1. 按 (y_min, x_min) 排序所有行
      2. 依次判断当前行与上一行是否属于同一段落
      3. 若属于同一段落则合并，否则开始新段落
      4. 额外检测段落首行缩进：如果某行 x_min 明显偏右且上下间距合理，可能是新段落首行
    """
    if not regions:
        return []

    # 按 y 坐标排序，同一行内按 x 排序
    sorted_regions = sorted(regions, key=lambda r: (r["y_min"], r["x_min"]))

    # 预计算全局平均字体高度
    avg_global_font_height = np.mean([r["font_height"] for r in sorted_regions])

    paragraphs = []
    current_group = [sorted_regions[0]]

    for i in range(1, len(sorted_regions)):
        prev = current_group[-1]
        curr = sorted_regions[i]

        should_merge = _should_merge_lines(prev, curr, avg_global_font_height)

        if should_merge:
            current_group.append(curr)
        else:
            paragraphs.append(_create_paragraph_from_group(current_group))
            current_group = [curr]

    # 处理最后一组
    if current_group:
        paragraphs.append(_create_paragraph_from_group(current_group))

    print(f"  [段落聚合] {len(regions)} 个OCR行 → {len(paragraphs)} 个段落")
    for i, para in enumerate(paragraphs):
        line_count = len(para["child_lines"])
        print(f"    段落{i}: [{para['label']}] '{para['text'][:60]}...' @ ({para['x_min']},{para['y_min']})-({para['x_max']},{para['y_max']}) lines={line_count}")

    return paragraphs


def _should_merge_lines(prev, curr, avg_global_font_height):
    """
    判断两行OCR文字是否应该合并为同一段落

    综合考虑垂直间距、水平对齐和字体高度三个维度
    """
    # 1. 垂直间距：当前行顶部与上一行底部的距离
    vertical_gap = curr["y_min"] - prev["y_max"]
    avg_font_height = (prev["font_height"] + curr["font_height"]) / 2
    # 避免字体高度为0
    avg_font_height = max(avg_font_height, 1)

    # 垂直间距条件：间距 < 阈值 × 字体高度
    gap_ok = vertical_gap < avg_font_height * PARAGRAPH_GAP_RATIO

    # 如果垂直间距为负（行重叠），也认为相邻
    if vertical_gap < 0:
        gap_ok = True

    # 2. 水平对齐：计算x范围的重叠比例
    overlap_start = max(prev["x_min"], curr["x_min"])
    overlap_end = min(prev["x_max"], curr["x_max"])
    overlap_width = max(0, overlap_end - overlap_start)
    min_width = max(1, min(prev["x_max"] - prev["x_min"], curr["x_max"] - curr["x_min"]))
    overlap_ratio = overlap_width / min_width

    # 水平重叠条件
    align_ok = overlap_ratio > PARAGRAPH_OVERLAP_RATIO

    # 3. 字体高度相似度
    height_ratio = min(prev["font_height"], curr["font_height"]) / max(prev["font_height"], curr["font_height"], 1)

    # 字体高度条件
    height_ok = height_ratio > PARAGRAPH_HEIGHT_RATIO

    # 4. 特殊情况：检测缩进（新段落首行可能缩进）
    # 如果当前行的x_min明显偏右，且垂直间距合理，可能是新段落
    indent_threshold = avg_global_font_height * 2
    curr_indent = curr["x_min"] - prev["x_min"]
    # 如果当前行缩进明显，且上一行末尾未到右边距，可能是新段落
    prev_right_margin = prev["x_max"]
    curr_right_margin = curr["x_max"]
    # 简单判断：如果缩进超过2个字符宽度，视为新段落
    if curr_indent > indent_threshold and curr_right_margin < prev_right_margin * 0.95:
        # 缩进+右对齐不同 → 可能是新段落，不合并
        return False

    # 综合判断
    return gap_ok and align_ok and height_ok


def _create_paragraph_from_group(group):
    """从一组OCR行创建段落数据结构"""
    x_min = min(r["x_min"] for r in group)
    y_min = min(r["y_min"] for r in group)
    x_max = max(r["x_max"] for r in group)
    y_max = max(r["y_max"] for r in group)

    # 组装段落文本：用空格连接各行（英文文本中行内通常是连续的）
    text = " ".join(r["text"].strip() for r in group if r["text"].strip())

    avg_font_height = int(np.mean([r["font_height"] for r in group]))

    # 判断标签：根据字体高度判断是否是标题
    label = "text"
    if len(group) == 1 and group[0]["font_height"] > avg_font_height * 1.5:
        label = "paragraph_title"

    # 稍微扩展bbox以确保覆盖所有文字
    pad = max(1, int(avg_font_height * 0.1))
    x_min = max(0, x_min - pad)
    y_min = max(0, y_min - pad)
    x_max = x_max + pad
    y_max = y_max + pad

    return {
        "label": label,
        "bbox": [x_min, y_min, x_max, y_max],
        "text": text,
        "child_lines": group,
        "font_height": avg_font_height,
        "x_min": x_min,
        "y_min": y_min,
        "x_max": x_max,
        "y_max": y_max,
    }


# ─────────────────── 颜色分析 ───────────────────

def analyze_region_colors(image_np, region):
    """
    分析文字区域的文字颜色和背景颜色
    策略与原版相同：灰度+二值化分离前景背景，统计颜色
    """
    x_min = max(0, region["x_min"])
    y_min = max(0, region["y_min"])
    x_max = min(image_np.shape[1], region["x_max"])
    y_max = min(image_np.shape[0], region["y_max"])

    roi = image_np[y_min:y_max, x_min:x_max]
    if roi.size == 0:
        return (0, 0, 0), (255, 255, 255)

    # 灰度化
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)

    # 自适应二值化确定前景背景 - 使用大津法
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 前景(文字)像素
    fg_mask = binary > 128
    # 背景像素
    bg_mask = binary <= 128

    # 检测前景/背景是否反转
    fg_ratio = np.sum(fg_mask) / (fg_mask.size + 1e-6)
    if fg_ratio > 0.5:
        fg_mask, bg_mask = bg_mask, fg_mask

    # 获取文字颜色（前景像素的中位色）
    if np.any(fg_mask):
        fg_pixels = roi[fg_mask]
        text_color = tuple(int(c) for c in np.median(fg_pixels, axis=0))
    else:
        text_color = (0, 0, 0)

    # 获取背景颜色（背景像素的中位色）
    if np.any(bg_mask):
        bg_pixels = roi[bg_mask]
        bg_color = tuple(int(c) for c in np.median(bg_pixels, axis=0))
    else:
        bg_color = (255, 255, 255)

    # 扩大背景采样区域：在bbox周围采样一圈
    font_height = region.get("font_height", 20)
    margin = max(3, int(font_height * 0.15))
    outer_x_min = max(0, x_min - margin)
    outer_y_min = max(0, y_min - margin)
    outer_x_max = min(image_np.shape[1], x_max + margin)
    outer_y_max = min(image_np.shape[0], y_max + margin)

    outer_bg_pixels = []
    if outer_y_min < y_min:
        strip = image_np[outer_y_min:y_min, outer_x_min:outer_x_max]
        outer_bg_pixels.append(strip.reshape(-1, 3))
    if outer_y_max > y_max:
        strip = image_np[y_max:outer_y_max, outer_x_min:outer_x_max]
        outer_bg_pixels.append(strip.reshape(-1, 3))
    if outer_x_min < x_min:
        strip = image_np[outer_y_min:outer_y_max, outer_x_min:x_min]
        outer_bg_pixels.append(strip.reshape(-1, 3))
    if outer_x_max > x_max:
        strip = image_np[outer_y_min:outer_y_max, x_max:outer_x_max]
        outer_bg_pixels.append(strip.reshape(-1, 3))

    if outer_bg_pixels:
        outer_pixels = np.concatenate(outer_bg_pixels, axis=0)
        outer_bg_color = tuple(int(c) for c in np.median(outer_pixels, axis=0))
        bg_color = tuple(int(0.5 * a + 0.5 * b) for a, b in zip(bg_color, outer_bg_color))

    return text_color, bg_color


def analyze_all_paragraph_colors(image_np, paragraphs):
    """分析所有段落的文字颜色和背景颜色"""
    print("  [颜色] 分析段落颜色...")
    for para in paragraphs:
        text_color, bg_color = analyze_region_colors(image_np, para)
        para["text_color"] = text_color
        para["bg_color"] = bg_color
        line_count = len(para.get("child_lines", []))
        print(f"    段落'{para['text'][:30]}': 文字色={text_color}, 背景色={bg_color}, 字体高度={para['font_height']}, 行数={line_count}")


# ─────────────────── LLM 翻译 ───────────────────

def translate_paragraphs_batch(config, paragraphs_in_batch):
    """
    使用LLM API批量翻译段落
    每个段落作为整体翻译，保留上下文语义连贯性

    返回：直接修改段落对象的 "translated" 字段
    """
    if not paragraphs_in_batch:
        return

    client = OpenAI(
        api_key=config["api_key"],
        base_url=config["base_url"],
        timeout=LLM_TIMEOUT,
    )

    # 构建翻译请求 - 每个段落带标签信息
    numbered_paragraphs = []
    for i, para in enumerate(paragraphs_in_batch):
        label = para.get("label", "text")
        text = para["text"]
        # 标题和正文使用不同标记，帮助LLM理解文本类型
        if label in TITLE_LABELS:
            numbered_paragraphs.append(f'{i+1}. [标题] {text}')
        else:
            numbered_paragraphs.append(f'{i+1}. {text}')

    prompt = f"""请将以下英文文本逐段翻译为中文。每段文字可能包含多个句子，请根据上下文进行连贯翻译。

要求：
1. 准确翻译，保持专业术语的准确性，注意联系上下文语义
2. 简洁自然，符合中文表达习惯
3. 如果原文是缩写或专有名词（如DPP, rEO, API等），可以保留原文
4. 标有[标题]的段落请翻译为简洁的标题风格
5. 每段翻译结果应为一段完整文本，不要拆分为多段
6. 只输出JSON，不要输出其他任何内容

待翻译文本：
{chr(10).join(numbered_paragraphs)}

输出格式：
{{"1": "翻译1", "2": "翻译2"}}"""

    try:
        response = client.chat.completions.create(
            model=config["model"],
            messages=[
                {"role": "system", "content": "你是一个专业的英中翻译专家，擅长技术文档翻译。你会根据段落上下文进行连贯翻译，确保语义准确。请严格按照JSON格式输出翻译结果，不要输出任何其他内容。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=8192,
        )

        msg = response.choices[0].message
        result_text = msg.content.strip() if msg.content else ""

        # 如果content为空，可能内容在reasoning字段中（推理模型）
        if not result_text and hasattr(msg, 'reasoning') and msg.reasoning:
            reasoning = msg.reasoning
            print(f"  [翻译] 内容为空，尝试从推理字段提取 (推理长度={len(reasoning)})...")
            json_match = re.search(r'\{[^{}]*\}', reasoning)
            if json_match:
                result_text = json_match.group()
            else:
                result_text = reasoning[-500:]

        if not result_text:
            print(f"  [翻译] 警告: LLM返回为空")
            for para in paragraphs_in_batch:
                para["translated"] = para["text"]
            return

        print(f"  [翻译] LLM返回 ({len(result_text)} 字符): {result_text[:300]}...")

        # 尝试从返回文本中提取JSON
        translations = {}
        batch_texts = [para["text"] for para in paragraphs_in_batch]

        # 方法1：直接解析整个返回文本为JSON
        try:
            clean_text = result_text
            if clean_text.startswith("```"):
                lines = clean_text.split("\n")
                clean_lines = [l for l in lines if not l.strip().startswith("```")]
                clean_text = "\n".join(clean_lines)

            parsed = json.loads(clean_text)
            if isinstance(parsed, dict):
                for key, value in parsed.items():
                    try:
                        idx = int(key) - 1
                        if 0 <= idx < len(batch_texts):
                            translated = str(value).strip().strip('"\'""''')
                            translations[idx] = translated
                    except (ValueError, IndexError):
                        pass
                print(f"  [翻译] JSON解析成功，匹配 {len(translations)} 条")
        except (json.JSONDecodeError, TypeError) as e:
            print(f"  [翻译] JSON解析失败: {e}")

        # 方法2：编号格式解析
        if len(translations) < len(batch_texts):
            print(f"  [翻译] JSON解析不完整，尝试编号格式解析...")
            lines = result_text.split("\n")
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                match = re.match(r'^"?(\d+)"?\s*[.、:：)\）]\s*(.+)$', line)
                if match:
                    idx = int(match.group(1)) - 1
                    translated = match.group(2).strip().rstrip('"\'').rstrip(',\uff0c')
                    if 0 <= idx < len(batch_texts) and idx not in translations:
                        translations[idx] = translated

        # 方法3：逐行对应兜底
        if len(translations) < len(batch_texts):
            print(f"  [翻译] 部分仍未匹配，尝试逐行对应...")
            translated_lines = []
            for line in result_text.split("\n"):
                line = line.strip()
                if not line or line.startswith("```") or line.startswith("{") or line.startswith("}"):
                    continue
                match = re.match(r'^"?(\d+)"?\s*[.、:：)\）]\s*(.+)$', line)
                if match:
                    translated_lines.append(match.group(2).strip().rstrip(',，'))
                elif not line.startswith('"') and len(line) > 1:
                    translated_lines.append(line)
            for i, t_line in enumerate(translated_lines):
                if i < len(batch_texts) and i not in translations:
                    translations[i] = t_line

        # 将翻译结果写入段落对象
        for i, para in enumerate(paragraphs_in_batch):
            if i in translations:
                para["translated"] = translations[i]
            else:
                para["translated"] = para["text"]
                print(f"  [翻译] 警告: 未获取到翻译: '{para['text'][:50]}'")

    except Exception as e:
        print(f"  [翻译] 错误: {e}")
        traceback.print_exc()
        for para in paragraphs_in_batch:
            para["translated"] = para["text"]


def translate_all_paragraphs(config, paragraphs):
    """翻译所有段落，分批处理"""
    print("  [翻译] 开始段落级翻译...")
    total = len(paragraphs)

    for batch_start in range(0, total, TRANSLATE_BATCH_SIZE):
        batch = paragraphs[batch_start:batch_start + TRANSLATE_BATCH_SIZE]
        batch_num = batch_start // TRANSLATE_BATCH_SIZE + 1
        total_batches = (total + TRANSLATE_BATCH_SIZE - 1) // TRANSLATE_BATCH_SIZE
        print(f"  [翻译] 批次 {batch_num}/{total_batches}: 翻译 {len(batch)} 个段落...")
        translate_paragraphs_batch(config, batch)

    success_count = sum(1 for p in paragraphs if p.get('translated', '') != p['text'])
    print(f"  [翻译] 翻译完成，成功 {success_count}/{total} 个段落")


# ─────────────────── 文字绘制 ───────────────────

def get_font(font_path, size):
    """获取指定大小的字体对象"""
    size = max(8, int(size))
    try:
        return ImageFont.truetype(font_path, size)
    except Exception:
        return ImageFont.load_default()


def calculate_font_size_for_region(font_path, translated_text, region_width, region_height, original_font_height):
    """
    计算适合区域的字体大小
    考虑中文字符宽度较大，需要自适应调整
    """
    base_size = original_font_height
    font_size = base_size
    font = get_font(font_path, font_size)

    dummy_img = Image.new("RGB", (1, 1))
    dummy_draw = ImageDraw.Draw(dummy_img)
    bbox = dummy_draw.textbbox((0, 0), translated_text, font=font)
    text_width = bbox[2] - bbox[0]

    # 如果文本太宽，需要缩小字体
    if text_width > region_width:
        scale = region_width / text_width
        font_size = max(8, int(font_size * scale * 0.95))
        font = get_font(font_path, font_size)

    # 如果仍然太高，进一步缩小
    bbox = dummy_draw.textbbox((0, 0), translated_text, font=font)
    text_height = bbox[3] - bbox[1]
    if text_height > region_height:
        scale = region_height / text_height
        font_size = max(8, int(font_size * scale * 0.9))
        font = get_font(font_path, font_size)

    return font_size


def wrap_text_to_width(text, font, max_width):
    """将文本按宽度换行，返回换行后的文本字符串"""
    dummy_img = Image.new("RGB", (1, 1))
    dummy_draw = ImageDraw.Draw(dummy_img)

    bbox = dummy_draw.textbbox((0, 0), text, font=font)
    if bbox[2] - bbox[0] <= max_width:
        return text

    lines = []
    current_line = ""
    for char in text:
        test_line = current_line + char
        bbox = dummy_draw.textbbox((0, 0), test_line, font=font)
        if bbox[2] - bbox[0] > max_width:
            if current_line:
                lines.append(current_line)
            current_line = char
        else:
            current_line = test_line
    if current_line:
        lines.append(current_line)

    return "\n".join(lines)


def draw_translated_paragraphs(pil_img, paragraphs, font_path):
    """
    在PIL图像上绘制翻译后的中文文本（段落级）

    策略：
    1. 先用背景色精确填充每个段落的原始文字区域
       - 优先使用 child_lines 中的 poly 精确填充每行文字
       - 确保完全遮盖原文，不覆盖相邻段落
    2. 在段落 bbox 内居中绘制译文
       - 根据段落类型（标题/正文）选择合适的字体大小
       - 自动换行和居中对齐
    """
    draw = ImageDraw.Draw(pil_img)

    for para in paragraphs:
        x_min = para["x_min"]
        y_min = para["y_min"]
        x_max = para["x_max"]
        y_max = para["y_max"]
        text_color = para["text_color"]
        bg_color = para["bg_color"]
        font_height = para["font_height"]
        translated = para.get("translated", para["text"])
        label = para.get("label", "text")
        child_lines = para.get("child_lines", [])

        region_width = x_max - x_min
        region_height = y_max - y_min

        if region_width < 5 or region_height < 5:
            continue

        # ── 步骤1：填充原文字区域 ──
        if child_lines:
            # 有精确的行级poly信息，逐行精确填充
            for line in child_lines:
                poly = line.get("poly")
                if poly is None:
                    # fallback: 用行的bbox矩形填充
                    lx1 = max(0, line["x_min"] - 1)
                    ly1 = max(0, line["y_min"] - 1)
                    lx2 = min(pil_img.width, line["x_max"] + 1)
                    ly2 = min(pil_img.height, line["y_max"] + 1)
                    draw.rectangle([lx1, ly1, lx2, ly2], fill=bg_color)
                    continue

                # 使用OCR四边形mask精确填充
                poly_points = [(int(p[0]), int(p[1])) for p in poly]
                # 从质心向外微扩展多边形，确保完全遮盖文字边缘
                centroid_x = float(np.mean(poly[:, 0]))
                centroid_y = float(np.mean(poly[:, 1]))
                expand = max(1, int(font_height * 0.08))
                expanded_poly = []
                for px, py in poly_points:
                    dx = px - centroid_x
                    dy = py - centroid_y
                    dist = max(1.0, (dx ** 2 + dy ** 2) ** 0.5)
                    expanded_poly.append((
                        max(0, min(pil_img.width, int(px + dx / dist * expand))),
                        max(0, min(pil_img.height, int(py + dy / dist * expand))),
                    ))
                draw.polygon(expanded_poly, fill=bg_color)
        else:
            # 无行级信息，用段落bbox整体填充
            draw.rectangle([x_min, y_min, x_max, y_max], fill=bg_color)

        # ── 步骤2：绘制译文 ──
        # 标题类段落使用稍大的字体
        title_boost = 1.1 if label in TITLE_LABELS else 1.0
        effective_font_height = int(font_height * title_boost)

        font_size = calculate_font_size_for_region(
            font_path, translated,
            region_width, region_height, effective_font_height
        )
        font = get_font(font_path, font_size)

        # 处理长文本换行
        wrapped_text = wrap_text_to_width(translated, font, region_width - 4)

        # 居中绘制文字
        lines = [l for l in wrapped_text.split("\n") if l]
        if not lines:
            continue

        line_spacing = int(font_size * 1.3)

        # 计算每行的宽度和高度
        line_sizes = []
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            line_sizes.append((bbox[2] - bbox[0], bbox[3] - bbox[1]))

        total_block_height = line_spacing * len(line_sizes)
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        start_y = center_y - total_block_height / 2

        for line_idx, line in enumerate(lines):
            if line_idx >= len(line_sizes):
                break
            line_w, line_h = line_sizes[line_idx]
            line_x = center_x - line_w / 2
            line_y = start_y + line_idx * line_spacing

            # 确保文字不超出图像边界
            line_x = max(0, min(line_x, pil_img.width - line_w))
            line_y = max(0, min(line_y, pil_img.height - line_h))

            draw.text(
                (line_x, line_y),
                line,
                fill=text_color,
                font=font,
            )

    return pil_img


# ─────────────────── 行级翻译模式（原版兼容） ───────────────────

def analyze_all_colors(image_np, regions):
    """分析所有区域的文字颜色和背景颜色（行级模式）"""
    print("  [颜色] 分析文字区域颜色...")
    for region in regions:
        text_color, bg_color = analyze_region_colors(image_np, region)
        region["text_color"] = text_color
        region["bg_color"] = bg_color


def translate_texts_batch(config, texts):
    """
    使用LLM API批量翻译文本（行级模式，原版逻辑）
    返回 {原文: 译文} 的映射字典
    """
    if not texts:
        return {}

    client = OpenAI(
        api_key=config["api_key"],
        base_url=config["base_url"],
        timeout=LLM_TIMEOUT,
    )

    numbered_texts = "\n".join([f'{i+1}. {t}' for i, t in enumerate(texts)])
    prompt = f"""请将以下英文文本逐条翻译为中文。严格按JSON格式输出，key为编号(字符串)，value为翻译结果。

要求：
1. 准确翻译，保持专业术语的准确性
2. 简洁自然，符合中文表达习惯
3. 如果原文是缩写或专有名词（如DPP, rEO, API等），可以保留原文
4. 只输出JSON，不要输出其他任何内容

待翻译文本：
{numbered_texts}

输出格式：
{{"1": "翻译1", "2": "翻译2"}}"""

    try:
        response = client.chat.completions.create(
            model=config["model"],
            messages=[
                {"role": "system", "content": "你是一个专业的英中翻译专家，擅长技术文档翻译。请严格按照JSON格式输出翻译结果，不要输出任何其他内容。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=8192,
        )

        msg = response.choices[0].message
        result_text = msg.content.strip() if msg.content else ""

        if not result_text and hasattr(msg, 'reasoning') and msg.reasoning:
            reasoning = msg.reasoning
            print(f"  [翻译] 内容为空，尝试从推理字段提取 (推理长度={len(reasoning)})...")
            json_match = re.search(r'\{[^{}]*\}', reasoning)
            if json_match:
                result_text = json_match.group()
            else:
                result_text = reasoning[-500:]

        if not result_text:
            print(f"  [翻译] 警告: LLM返回为空")
            return {}

        print(f"  [翻译] LLM返回 ({len(result_text)} 字符): {result_text[:300]}...")

        translations = {}

        try:
            clean_text = result_text
            if clean_text.startswith("```"):
                lines = clean_text.split("\n")
                clean_lines = [l for l in lines if not l.strip().startswith("```")]
                clean_text = "\n".join(clean_lines)

            parsed = json.loads(clean_text)
            if isinstance(parsed, dict):
                for key, value in parsed.items():
                    try:
                        idx = int(key) - 1
                        if 0 <= idx < len(texts):
                            translated = str(value).strip().strip('"\'""''')
                            translations[texts[idx]] = translated
                    except (ValueError, IndexError):
                        pass
                print(f"  [翻译] JSON解析成功，匹配 {len(translations)} 条")
        except (json.JSONDecodeError, TypeError) as e:
            print(f"  [翻译] JSON解析失败: {e}")

        if len(translations) < len(texts):
            print(f"  [翻译] JSON解析不完整，尝试编号格式解析...")
            lines = result_text.split("\n")
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                match = re.match(r'^"?(\d+)"?\s*[.、:：)\）]\s*(.+)$', line)
                if match:
                    idx = int(match.group(1)) - 1
                    translated = match.group(2).strip().rstrip('"\'').rstrip(',\uff0c')
                    if 0 <= idx < len(texts) and texts[idx] not in translations:
                        translations[texts[idx]] = translated

        if len(translations) < len(texts):
            print(f"  [翻译] 部分仍未匹配，尝试逐行对应...")
            translated_lines = []
            for line in result_text.split("\n"):
                line = line.strip()
                if not line or line.startswith("```") or line.startswith("{") or line.startswith("}"):
                    continue
                match = re.match(r'^"?(\d+)"?\s*[.、:：)\）]\s*(.+)$', line)
                if match:
                    translated_lines.append(match.group(2).strip().rstrip(',，'))
                elif not line.startswith('"') and len(line) > 1:
                    translated_lines.append(line)
            for i, t_line in enumerate(translated_lines):
                if i < len(texts) and texts[i] not in translations:
                    translations[texts[i]] = t_line

        return translations

    except Exception as e:
        print(f"  [翻译] 错误: {e}")
        traceback.print_exc()
        return {}


def translate_all_regions(config, regions):
    """翻译所有区域的文本（行级模式，原版逻辑）"""
    print("  [翻译] 开始行级翻译...")
    all_texts = [r["text"] for r in regions]
    all_translations = {}

    for batch_start in range(0, len(all_texts), TRANSLATE_BATCH_SIZE):
        batch = all_texts[batch_start:batch_start + TRANSLATE_BATCH_SIZE]
        batch_num = batch_start // TRANSLATE_BATCH_SIZE + 1
        total_batches = (len(all_texts) + TRANSLATE_BATCH_SIZE - 1) // TRANSLATE_BATCH_SIZE
        print(f"  [翻译] 批次 {batch_num}/{total_batches}: 翻译 {len(batch)} 条文本...")
        batch_translations = translate_texts_batch(config, batch)
        all_translations.update(batch_translations)

    for region in regions:
        original = region["text"]
        if original in all_translations:
            region["translated"] = all_translations[original]
        else:
            region["translated"] = original
            print(f"  [翻译] 警告: 未获取到翻译: '{original[:50]}'")

    success_count = sum(1 for r in regions if r['translated'] != r['text'])
    print(f"  [翻译] 翻译完成，成功 {success_count}/{len(regions)} 条")


def draw_translated_text(pil_img, regions, font_path):
    """
    在PIL图像上绘制翻译后的中文文本（行级模式，原版逻辑）
    """
    draw = ImageDraw.Draw(pil_img)

    for region in regions:
        x_min = region["x_min"]
        y_min = region["y_min"]
        x_max = region["x_max"]
        y_max = region["y_max"]
        text_color = region["text_color"]
        bg_color = region["bg_color"]
        font_height = region["font_height"]
        translated = region["translated"]

        region_width = x_max - x_min
        region_height = y_max - y_min

        if region_width < 5 or region_height < 5:
            continue

        # 1. 用背景色精确填充原文字区域
        poly = region["poly"]
        poly_points = [(int(p[0]), int(p[1])) for p in poly]
        centroid_x = float(np.mean(poly[:, 0]))
        centroid_y = float(np.mean(poly[:, 1]))
        expand = max(1, int(font_height * 0.05))
        expanded_poly = []
        for px, py in poly_points:
            dx = px - centroid_x
            dy = py - centroid_y
            dist = max(1.0, (dx ** 2 + dy ** 2) ** 0.5)
            expanded_poly.append((
                max(0, min(pil_img.width, int(px + dx / dist * expand))),
                max(0, min(pil_img.height, int(py + dy / dist * expand))),
            ))
        draw.polygon(expanded_poly, fill=bg_color)

        # 2. 计算合适的字体大小
        font_size = calculate_font_size_for_region(
            font_path, translated,
            region_width, region_height, font_height
        )
        font = get_font(font_path, font_size)

        # 3. 处理长文本换行
        wrapped_text = wrap_text_to_width(translated, font, region_width - 4)

        # 4. 居中绘制文字
        lines = [l for l in wrapped_text.split("\n") if l]
        if not lines:
            continue

        line_spacing = int(font_size * 1.3)

        line_sizes = []
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            line_sizes.append((bbox[2] - bbox[0], bbox[3] - bbox[1]))

        total_block_height = line_spacing * len(line_sizes)
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        start_y = center_y - total_block_height / 2

        for line_idx, line in enumerate(lines):
            if line_idx >= len(line_sizes):
                break
            line_w, line_h = line_sizes[line_idx]
            line_x = center_x - line_w / 2
            line_y = start_y + line_idx * line_spacing

            line_x = max(0, min(line_x, pil_img.width - line_w))
            line_y = max(0, min(line_y, pil_img.height - line_h))

            draw.text(
                (line_x, line_y),
                line,
                fill=text_color,
                font=font,
            )

    return pil_img


# ─────────────────── 目录扫描 ───────────────────

def scan_image_files(input_dir):
    """
    递归扫描目录下所有支持的图片文件

    返回: [(absolute_path, relative_path_from_input_dir), ...]
    """
    input_dir = Path(input_dir).resolve()
    if not input_dir.is_dir():
        raise ValueError(f"输入路径不是目录: {input_dir}")

    image_files = []
    for filepath in sorted(input_dir.rglob("*")):
        if filepath.is_file() and filepath.suffix.lower() in IMAGE_EXTENSIONS:
            rel_path = filepath.relative_to(input_dir)
            image_files.append((filepath, rel_path))

    return image_files


def resolve_output_path(image_abs_path, image_rel_path, input_dir, output_dir, same_dir):
    """
    根据输出策略计算原图备份路径和翻译结果保存路径

    参数:
      image_abs_path: 图片的绝对路径
      image_rel_path: 相对于输入目录的相对路径 (如 "subdir/page.png")
      input_dir: 输入目录的绝对路径
      output_dir: 输出目录的绝对路径
      same_dir: 是否输出到同一目录 (未指定 -o 或 -o 与输入相同)

    返回: (org_backup_path, translated_output_path)

    规则:
      - same_dir=True: 原文件重命名加 org_ 前缀, 翻译后用原文件名
        例: /input/a.png → 备份为 /input/org_a.png, 翻译后保存为 /input/a.png
      - same_dir=False: 在输出目录下复制子目录结构, 不加 org_ 前缀
        例: /input/sub/a.png → 输出 /output/sub/a.png (原文件不备份到输出目录)
    """
    if same_dir:
        # 同目录模式: 原文件重命名为 org_ 前缀
        parent = image_abs_path.parent
        org_path = parent / f"org_{image_abs_path.name}"
        output_path = image_abs_path  # 翻译后覆盖原位置（原文件已先被rename走）
        return org_path, output_path
    else:
        # 不同目录模式: 在输出目录下保持子目录结构
        target_dir = output_dir / image_rel_path.parent
        os.makedirs(target_dir, exist_ok=True)
        output_path = target_dir / image_rel_path.name
        # 不需要 org_ 备份，输出到不同目录
        return None, output_path


# ─────────────────── 单图处理 ───────────────────

def process_single_image(image_path, mode, structure_pipeline, ocr, llm_config, font_path,
                         input_dir, output_dir, same_dir):
    """
    处理单张图片的完整流程

    参数:
      image_path: 图片绝对路径 (Path对象)
      mode: 翻译模式 ("structure" / "paragraph" / "line")
      structure_pipeline: PPStructureV3 管线 (可能为None)
      ocr: PaddleOCR 实例
      llm_config: LLM API 配置
      font_path: 中文字体路径
      input_dir: 输入目录绝对路径
      output_dir: 输出目录绝对路径
      same_dir: 是否输出到同一目录
    """
    image_path = Path(image_path)
    if not image_path.exists():
        print(f"  错误: 图片不存在: {image_path}")
        return None

    # 计算相对路径
    image_rel_path = image_path.relative_to(input_dir)
    print(f"\n{'='*60}")
    print(f"处理图片 ({mode}模式): {image_rel_path}")
    print(f"{'='*60}")

    # ── 1. 计算输出路径 & 备份原图 ──
    org_backup_path, translated_path = resolve_output_path(
        image_path, image_rel_path, input_dir, output_dir, same_dir
    )

    if same_dir:
        # 同目录: 先把原文件重命名为 org_ 前缀
        if org_backup_path.exists():
            print(f"  [备份] 已存在备份文件: {org_backup_path.name}，将使用该备份作为源图")
            # 备份已存在（可能是之前处理过），直接用备份作为源
            # 同时删除可能存在的已翻译版本，确保重新处理
            if image_path.exists():
                image_path.unlink()
        else:
            image_path.rename(str(org_backup_path))
            print(f"  [备份] 原图已重命名: {image_path.name} → {org_backup_path.name}")
        # 源图像统一使用 org_backup_path
        source_image_path = org_backup_path
    else:
        # 不同目录: 不需要备份，直接复制到输出目录
        target_dir = translated_path.parent
        os.makedirs(target_dir, exist_ok=True)
        source_image_path = image_path
        print(f"  [输出] 翻译后将保存到: {translated_path}")

    # ── 2. OCR识别 ──
    ocr_regions = run_ocr(ocr, str(source_image_path))
    if not ocr_regions:
        print("  [跳过] 未识别到文字区域")
        return None

    # ── 3. 段落提取 ──
    paragraphs = None
    if mode == "structure" and structure_pipeline is not None:
        paragraphs = run_structure_analysis(structure_pipeline, str(source_image_path), ocr_regions)
        if not paragraphs:
            print("  [回退] 布局识别无结果，使用启发式段落聚合...")
            paragraphs = group_regions_into_paragraphs(ocr_regions)
    elif mode == "paragraph":
        paragraphs = group_regions_into_paragraphs(ocr_regions)
    # line 模式不需要段落

    # ── 4. 颜色分析 ──
    img_cv = cv_imread(source_image_path)
    if img_cv is None:
        print(f"  [错误] 无法读取图片: {source_image_path}")
        return None
    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

    if mode == "line":
        analyze_all_colors(img_rgb, ocr_regions)
    else:
        if paragraphs:
            analyze_all_paragraph_colors(img_rgb, paragraphs)

    # ── 5. 翻译 ──
    if mode == "line":
        translate_all_regions(llm_config, ocr_regions)
    else:
        if paragraphs:
            translate_all_paragraphs(llm_config, paragraphs)

    # ── 6. 绘制 ──
    pil_img = pil_imread(source_image_path)
    if mode == "line":
        print("  [绘制] 在图像上绘制中文翻译 (行级)...")
        pil_img = draw_translated_text(pil_img, ocr_regions, font_path)
    else:
        if paragraphs:
            print("  [绘制] 在图像上绘制中文翻译 (段落级)...")
            pil_img = draw_translated_paragraphs(pil_img, paragraphs, font_path)

    # ── 7. 保存 ──
    fmt = image_path.suffix.lower().lstrip('.')
    if fmt == 'jpg':
        fmt = 'jpeg'
    save_kwargs = {}
    if fmt == 'jpeg':
        save_kwargs['quality'] = 95
    pil_imwrite(translated_path, pil_img, fmt=fmt.upper(), **save_kwargs)
    print(f"  [保存] 翻译后的图片已保存: {translated_path}")

    # ── 8. 结果汇总 ──
    if mode == "line":
        print(f"\n  [结果汇总]")
        print(f"  {'区域':<4} {'原文':<40} {'译文':<40} {'文字色':<18} {'背景色':<18} {'字体高度':<8}")
        print(f"  {'-'*128}")
        for i, r in enumerate(ocr_regions):
            print(f"  {i:<4} {r['text'][:38]:<40} {r['translated'][:38]:<40} {str(r['text_color']):<18} {str(r['bg_color']):<18} {r['font_height']:<8}")
    elif paragraphs:
        _print_paragraph_results(paragraphs)

    return translated_path


def _print_paragraph_results(paragraphs):
    """打印段落级翻译结果汇总"""
    print(f"\n  [结果汇总]")
    print(f"  {'段落':<4} {'标签':<16} {'原文':<40} {'译文':<40} {'文字色':<18} {'背景色':<18}")
    print(f"  {'-'*136}")
    for i, p in enumerate(paragraphs):
        print(f"  {i:<4} {p['label']:<16} {p['text'][:38]:<40} {p.get('translated','')[:38]:<40} {str(p['text_color']):<18} {str(p['bg_color']):<18}")


# ─────────────────── 入口 ───────────────────

def main():
    """主函数"""
    print("=" * 60)
    print("图片文字识别翻译重绘工具 v2 - 段落级翻译优化版")
    print("=" * 60)

    parser = argparse.ArgumentParser(
        description="图片文字识别翻译重绘工具 - 传入目录自动遍历，支持段落级翻译",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
翻译模式说明:
  structure  (默认): 使用PPStructureV3进行文档布局识别，自动检测段落边界，
                     整段翻译保证上下文语义连贯。适合文档类图片。
  paragraph:        使用启发式算法将OCR行聚合为段落，整段翻译。
                     适合非文档类图片或PPStructureV3不可用时。
  line:             原始行级翻译模式，每行独立翻译。用于效果对比。

输出规则:
  不指定 -o:        在原目录中，原文件重命名加 org_ 前缀，翻译后用原文件名
  指定 -o (不同目录): 在输出目录下复制输入目录的子目录结构，不加 org_ 前缀
  指定 -o (同目录):   等同于不指定 -o

示例:
  python image-translate.py ./images
  python image-translate.py ./images -o ./translated
  python image-translate.py --mode paragraph ./images
  python image-translate.py --mode line ./images -o ./output
        """
    )
    parser.add_argument("input_dir", help="输入目录路径，将递归处理目录下所有图片")
    parser.add_argument(
        "--mode", "-m",
        choices=["structure", "paragraph", "line"],
        default="structure",
        help="翻译模式: structure(布局识别), paragraph(段落聚合), line(行级翻译)"
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="输出目录路径。不指定则在原目录备份(org_前缀)后替换"
    )

    args = parser.parse_args()

    # 解析输入目录
    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        print(f"错误: 输入路径不是目录: {input_dir}")
        sys.exit(1)

    # 解析输出目录 & same_dir 标志
    if args.output is None:
        output_dir = input_dir
        same_dir = True
    else:
        output_dir = Path(args.output).resolve()
        # 判断输出目录是否与输入目录相同
        same_dir = (output_dir == input_dir)

    if same_dir:
        print(f"\n  [输出模式] 原址备份替换 (org_前缀)")
    else:
        print(f"\n  [输出模式] 输出到不同目录: {output_dir}")
        os.makedirs(output_dir, exist_ok=True)

    # 加载配置
    print("\n[0] 加载配置...")
    llm_config = load_env_config()
    font_path = find_chinese_font()

    # 初始化OCR
    ocr = init_ocr()

    # 根据模式初始化
    structure_pipeline = None
    mode = args.mode
    if mode == "structure":
        structure_pipeline = init_structure_pipeline()
        if structure_pipeline is None:
            print("  [回退] PPStructureV3不可用，切换到段落聚合模式")
            mode = "paragraph"

    # 扫描图片文件
    print(f"\n[2] 扫描图片文件: {input_dir}")
    image_files = scan_image_files(input_dir)
    if not image_files:
        print("  未找到任何图片文件")
        sys.exit(1)

    print(f"  找到 {len(image_files)} 张图片:")
    for abs_path, rel_path in image_files:
        print(f"    {rel_path}")

    print(f"\n  [模式] 翻译模式: {mode}")

    # 处理每张图片
    results = []
    failed = []
    for idx, (abs_path, rel_path) in enumerate(image_files):
        try:
            print(f"\n>>> [{idx+1}/{len(image_files)}] 处理: {rel_path}")
            result = process_single_image(
                abs_path, mode, structure_pipeline, ocr, llm_config, font_path,
                input_dir, output_dir, same_dir
            )
            if result:
                results.append(result)
            else:
                failed.append(str(rel_path))
        except Exception as e:
            print(f"  [错误] 处理 {rel_path} 时出错: {e}")
            traceback.print_exc()
            failed.append(str(rel_path))

    print(f"\n{'='*60}")
    print(f"全部处理完成！成功 {len(results)}/{len(image_files)} 张图片")
    if failed:
        print(f"失败/跳过 {len(failed)} 张: {', '.join(failed)}")
    print(f"输入目录: {input_dir}")
    if same_dir:
        print(f"输出模式: 原址备份替换 (原图备份为 org_ 前缀)")
    else:
        print(f"输出目录: {output_dir}")
    print(f"翻译模式: {mode}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
