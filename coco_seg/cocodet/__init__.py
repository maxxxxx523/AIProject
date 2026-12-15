"""COCO 2017 + YOLO26s 目标检测工具包。

模块划分
--------
* :mod:`cocodet.constants`  80 类名称 / 91<->80 类别映射
* :mod:`cocodet.dataset`    目录布局、目录联接、data.yaml 生成
* :mod:`cocodet.convert`    COCO instances 标注 -> YOLO txt 标签
* :mod:`cocodet.results`    预测结果导出（YOLO txt / JSON / 统计）
* :mod:`cocodet.model`      模型加载
* :mod:`cocodet.utils`      通用工具
"""

from __future__ import annotations

from .constants import CAT91_TO_CONTIGUOUS, COCO80_NAMES, COCO80_TO_CAT91, NUM_CLASSES

__version__ = "0.1.0"

__all__ = [
    "CAT91_TO_CONTIGUOUS",
    "COCO80_NAMES",
    "COCO80_TO_CAT91",
    "NUM_CLASSES",
    "__version__",
]
