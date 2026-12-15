"""把 COCO2017 的实例标注（``instances_*.json``）转换成 YOLO 目标检测标签。

转换规则
--------
1. 直接使用 annotation 的 ``bbox`` 字段（COCO 格式 ``[x, y, w, h]``，绝对像素）；
2. 裁剪到图像范围内，宽或高 <= 0 的框丢弃；
3. 归一化成 ``cls cx cy w h``（cx/cy/w/h 均除以图像宽高，保留 6 位小数）；
4. 跳过 ``iscrowd=1`` 的标注（COCO 中的"人群/忽略区域"，Ultralytics 也会跳过）；
5. 跳过官方 91 类里没有映射到 80 类的类别（如 ``street sign``）。

每张图对应一个同名 ``.txt`` 文件；即使图中没有有效目标也会写入空文件，
避免训练日志里出现大量 "missing labels" 警告。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from .constants import CAT91_TO_CONTIGUOUS, COCO80_NAMES, NUM_CLASSES
from .utils import get_logger, human_int

logger = get_logger("cocodet.convert")


@dataclass
class ConvertStats:
    """单个 split 的转换统计。"""

    split: str = ""
    images: int = 0
    written: int = 0
    skipped_existing: int = 0
    objects: int = 0
    skipped_crowd: int = 0
    skipped_unmapped: int = 0
    skipped_invalid: int = 0
    empty_labels: int = 0
    boxes_per_class: np.ndarray = field(
        default_factory=lambda: np.zeros(NUM_CLASSES, dtype=np.int64)
    )

    def as_dict(self) -> dict[str, Any]:
        """生成用于日志 / JSON 的摘要。"""
        return {
            "split": self.split,
            "images": self.images,
            "written": self.written,
            "skipped_existing": self.skipped_existing,
            "objects": self.objects,
            "objects_per_image": round(self.objects / self.written, 3) if self.written else 0.0,
            "skipped_crowd": self.skipped_crowd,
            "skipped_unmapped": self.skipped_unmapped,
            "skipped_invalid": self.skipped_invalid,
            "empty_labels": self.empty_labels,
            "top_classes": self.top_classes(8),
        }

    def top_classes(self, k: int = 8) -> list[dict[str, Any]]:
        """按目标数返回出现最多的前 k 个类别。"""
        total = int(self.boxes_per_class.sum())
        if total == 0:
            return []
        order = np.argsort(-self.boxes_per_class)[:k]
        return [
            {
                "id": int(i),
                "name": COCO80_NAMES[i],
                "objects": int(self.boxes_per_class[i]),
                "ratio": round(float(self.boxes_per_class[i]) / total, 4),
            }
            for i in order
            if self.boxes_per_class[i] > 0
        ]


# ---------------------------------------------------------------------------
# 单条标注 -> YOLO 行
# ---------------------------------------------------------------------------
def bbox_to_yolo(
    bbox: list[float] | tuple[float, ...],
    width: int,
    height: int,
) -> tuple[float, float, float, float] | None:
    """COCO ``[x, y, w, h]`` -> 归一化 ``(cx, cy, w, h)``；无效框返回 ``None``。"""
    if bbox is None or len(bbox) != 4:
        return None
    x, y, w, h = (float(v) for v in bbox)
    if not all(np.isfinite([x, y, w, h])):
        return None

    # 裁剪到图像范围（COCO 里偶尔有越界或负坐标）
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 1e-6 or bh <= 1e-6:
        return None

    cx = min(max((x1 + x2) / 2.0 / width, 0.0), 1.0)
    cy = min(max((y1 + y2) / 2.0 / height, 0.0), 1.0)
    nw = min(max(bw / width, 0.0), 1.0)
    nh = min(max(bh / height, 0.0), 1.0)
    return cx, cy, nw, nh


def annotation_to_line(
    annotation: dict[str, Any],
    width: int,
    height: int,
    stats: ConvertStats | None = None,
) -> str | None:
    """把一条 annotation 转成 ``"cls cx cy w h"`` 字符串。"""
    if annotation.get("iscrowd", 0):
        if stats is not None:
            stats.skipped_crowd += 1
        return None

    cls_id = CAT91_TO_CONTIGUOUS.get(int(annotation.get("category_id", -1)))
    if cls_id is None:
        if stats is not None:
            stats.skipped_unmapped += 1
        return None

    box = bbox_to_yolo(annotation.get("bbox"), width, height)
    if box is None:
        if stats is not None:
            stats.skipped_invalid += 1
        return None

    cx, cy, bw, bh = box
    if stats is not None:
        stats.objects += 1
        stats.boxes_per_class[cls_id] += 1
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


# ---------------------------------------------------------------------------
# 整个 split
# ---------------------------------------------------------------------------
def load_coco_annotations(ann_path: str | Path) -> dict[str, Any]:
    """读取 COCO 标注 JSON（train 标注约 450 MB，注意内存占用）。"""
    ann_path = Path(ann_path)
    if not ann_path.is_file():
        raise FileNotFoundError(f"找不到标注文件: {ann_path}")
    logger.info("读取标注文件 %s (%.1f MB) ...", ann_path, ann_path.stat().st_size / 1e6)
    with ann_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def convert_split(
    annotation_json: str | Path,
    output_label_dir: str | Path,
    split: str = "",
    overwrite: bool = False,
    limit: int | None = None,
) -> ConvertStats:
    """把一个 split 的所有实例标注转换成同名 ``.txt`` YOLO 标签。

    Args:
        annotation_json: ``instances_train2017.json`` / ``instances_val2017.json``
        output_label_dir: 输出目录，例如 ``datasets/coco/labels/train2017``
        split: 仅用于日志
        overwrite: 是否覆盖已存在的标签
        limit: 只处理前 N 张图（调试用）

    Returns:
        :class:`ConvertStats`
    """
    ann_path = Path(annotation_json)
    out_dir = Path(output_label_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = ConvertStats(split=split or ann_path.stem)

    data = load_coco_annotations(ann_path)
    images: list[dict[str, Any]] = data.get("images", [])
    annotations: list[dict[str, Any]] = data.get("annotations", [])
    if not images:
        raise RuntimeError(f"{ann_path} 中没有 images 字段")
    logger.info(
        "%s: %s 张图片, %s 条标注",
        split or ann_path.stem, human_int(len(images)), human_int(len(annotations)),
    )

    # 按 image_id 分组，避免每张图都遍历全量标注
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        by_image[int(ann["image_id"])].append(ann)

    total = len(images) if limit is None else min(len(images), limit)
    for img in tqdm(images[:total], desc=f"convert {split or ann_path.stem}", unit="img"):
        stats.images += 1
        stem = Path(str(img["file_name"])).stem
        label_path = out_dir / f"{stem}.txt"

        if label_path.exists() and not overwrite:
            stats.skipped_existing += 1
            continue

        width, height = int(img["width"]), int(img["height"])
        lines: list[str] = []
        for ann in by_image.get(int(img["id"]), []):
            line = annotation_to_line(ann, width, height, stats)
            if line is not None:
                lines.append(line)

        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if not lines:
            stats.empty_labels += 1
        stats.written += 1

    return stats


def class_histogram(stats: ConvertStats) -> Counter:
    """返回 ``{类别名: 目标数}``，便于打印/保存。"""
    return Counter(
        {COCO80_NAMES[i]: int(v) for i, v in enumerate(stats.boxes_per_class) if v > 0}
    )
