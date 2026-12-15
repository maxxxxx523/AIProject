# -*- coding: utf-8 -*-
"""统一的模型入口：像 ``from ultralytics import YOLO`` 一样使用混合语义分割模型。

示例
----
::

    from hybrid import YOLO26Seg

    model = YOLO26Seg("configs/yolo26_sem_tr.yaml")     # 从结构定义新建
    model.train(data="datasets/VOC2012_seg/data.yaml", epochs=80, pretrained="yolo26n.pt")

    model = YOLO26Seg("runs/semantic/yolo26semtr_voc/weights/best.pt")   # 加载训练好的权重
    results = model.predict(source="datasets/VOC2012_seg/images/val", save=True)
    model.val(data="datasets/VOC2012_seg/data.yaml")
"""

from __future__ import annotations

from pathlib import Path

from ultralytics.engine.model import Model
from ultralytics.models.yolo.semantic import (
    SemanticSegmentationPredictor,
    SemanticSegmentationValidator,
)

from .model import YOLO26SemTransformer
from .trainer import HybridSemanticTrainer

__all__ = ["YOLO26Seg"]


class YOLO26Seg(Model):
    """YOLO26 + Transformer 语义分割模型的高级封装。

    通过重写 ``task_map``，把 Ultralytics 的 ``model/trainer/validator/predictor``
    绑定为与本模型兼容的实现，因此 ``train/val/predict/export`` 等接口与官方
    ``YOLO`` 类完全一致。
    """

    def __init__(
        self,
        model: str | Path = "configs/yolo26_sem_tr.yaml",
        task: str = "semantic",
        verbose: bool = False,
    ):
        """初始化。

        Args:
            model: 模型 YAML 路径，或训练好的 ``.pt`` 权重路径。
            task: 任务类型，本模型为 ``semantic``（语义分割）。
            verbose: 是否打印加载信息。
        """
        super().__init__(model=model, task=task, verbose=verbose)

    @property
    def task_map(self) -> dict[str, dict[str, type]]:
        """任务 -> 模型/训练器/验证器/预测器 的映射表。"""
        return {
            "semantic": {
                "model": YOLO26SemTransformer,
                "trainer": HybridSemanticTrainer,
                "validator": SemanticSegmentationValidator,
                "predictor": SemanticSegmentationPredictor,
            }
        }
