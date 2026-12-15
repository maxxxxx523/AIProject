"""COCO 2017 目标检测任务的常量定义。

COCO 官方 ``instances_*.json`` 用 91 类编号（1..90，中间有空洞），
而 YOLO 格式要求类别从 0 开始连续编号，这里维护 91 <-> 0..79 的双向映射，
顺序与 Ultralytics ``coco.yaml`` 完全一致。
"""

from __future__ import annotations

# 80 个类别名称（顺序必须与 COCO80_TO_CAT91 一一对应）
COCO80_NAMES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

# 连续 id (0..79) -> COCO 官方 category_id
COCO80_TO_CAT91: list[int] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
]

# COCO 官方 category_id -> 连续 id (0..79)
CAT91_TO_CONTIGUOUS: dict[int, int] = {
    cat_id: idx for idx, cat_id in enumerate(COCO80_TO_CAT91)
}

NUM_CLASSES = len(COCO80_NAMES)  # 80

assert NUM_CLASSES == 80, f"COCO80_NAMES 长度应为 80，实际为 {NUM_CLASSES}"
assert len(COCO80_TO_CAT91) == 80, "COCO80_TO_CAT91 长度应为 80"

__all__ = [
    "CAT91_TO_CONTIGUOUS",
    "COCO80_NAMES",
    "COCO80_TO_CAT91",
    "NUM_CLASSES",
]
