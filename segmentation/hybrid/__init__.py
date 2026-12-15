# -*- coding: utf-8 -*-
"""hybrid —— 基于 YOLO26 与 Transformer 的语义分割模型。

对外接口
--------
* :class:`YOLO26Seg`             : 高级封装（train / val / predict），用法同 ``ultralytics.YOLO``
* :class:`YOLO26SemTransformer`  : 底层模型（可直接 ``.state_dict()`` / ``.cuda()``）
* :class:`HybridSemanticTrainer` : 训练器
* :mod:`hybrid.transformer`      : Transformer 组件（AIFI / C2TF / TCFM / 位置编码等）
"""

from .model import YOLO26SemTransformer, parse_hybrid_model
from .trainer import HybridSemanticTrainer
from .transformer import (
    AIFI,
    C2TF,
    TCFM,
    CrossAttention,
    MultiheadAttention,
    TransformerEncoderLayer,
    WindowTransformerLayer,
)
from .yolo import YOLO26Seg

__version__ = "2.0.0"

__all__ = [
    "YOLO26Seg",
    "YOLO26SemTransformer",
    "HybridSemanticTrainer",
    "parse_hybrid_model",
    "AIFI",
    "C2TF",
    "TCFM",
    "CrossAttention",
    "MultiheadAttention",
    "TransformerEncoderLayer",
    "WindowTransformerLayer",
    "__version__",
]
