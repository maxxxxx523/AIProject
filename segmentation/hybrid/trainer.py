# -*- coding: utf-8 -*-
"""YOLO26-SemTR 的训练器：在官方 SemanticSegmentationTrainer 上补充预训练权重加载。

Ultralytics 的 ``get_model`` 只有在 ``weights`` 非空时才加载权重；从 YAML 新建模型时
(``weights=None``) 它不会读取 ``args.pretrained``。本训练器补上这一环：

1. ``weights`` 非空（断点续训 / 从 .pt 微调）→ 直接加载；
2. 否则若 ``args.pretrained`` 指向存在的 .pt → 用 "同名+同形状" 策略迁移
   YOLO26 主干/颈部卷积权重（Transformer 层与语义分割头保持随机初始化）；
3. 否则从头训练并给出提示。
"""

from __future__ import annotations

from pathlib import Path

from ultralytics.models.yolo.semantic import SemanticSegmentationTrainer
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOGGER, RANK, colorstr

from .model import PROJECT_ROOT, YOLO26SemTransformer

__all__ = ["HybridSemanticTrainer", "resolve_pretrained"]

#: 默认预训练权重（相对于项目根目录）
DEFAULT_PRETRAINED = "yolo26n.pt"


def resolve_pretrained(pretrained) -> Path | None:
    """把 ``pretrained`` 参数解析成一个具体存在的 .pt 路径（找不到则返回 None）。"""
    if pretrained is None or pretrained is False:
        return None
    if isinstance(pretrained, (str, Path)):
        p = Path(pretrained)
        if not p.is_absolute() and not p.exists():
            alt = PROJECT_ROOT / p
            if alt.exists():
                p = alt
        if p.suffix == ".pt" and p.exists():
            return p
        LOGGER.warning(f"{colorstr('hybrid:')} pretrained weights not found, training from scratch: {pretrained}")
        return None
    if pretrained is True:  # 默认权重
        for p in (PROJECT_ROOT / DEFAULT_PRETRAINED, Path(DEFAULT_PRETRAINED)):
            if p.exists():
                return p
        LOGGER.warning(
            f"{colorstr('hybrid:')} default pretrained weights {DEFAULT_PRETRAINED} not found, "
            f"training from scratch. Place it in {PROJECT_ROOT} or pass --pretrained."
        )
    return None


class HybridSemanticTrainer(SemanticSegmentationTrainer):
    """YOLO26-SemTR 专用训练器（自动迁移 yolo26n.pt 的卷积主干/颈部权重）。"""

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        """构建混合语义分割模型并加载预训练权重。

        Args:
            cfg: 模型 YAML 路径或配置字典。
            weights: 已加载的模型/权重字典（续训或从 .pt 微调时由上游传入）。
            verbose: 是否打印结构信息。

        Returns:
            (YOLO26SemTransformer): 构建好的模型。
        """
        verbose = bool(verbose) and RANK in {-1, 0}
        model = YOLO26SemTransformer(
            cfg,
            ch=self.data.get("channels", 3),
            nc=self.data["nc"],
            verbose=verbose,
        )
        model.task = "semantic"

        if weights is not None:
            # 续训 / 从自训练权重微调：加载能匹配上的全部参数
            model.load(weights, verbose=verbose)
            return model

        # 从 YAML 新建：尝试迁移官方 YOLO26 预训练权重
        pretrained_path = resolve_pretrained(self.args.pretrained)
        if pretrained_path is not None:
            LOGGER.info(f"{colorstr('hybrid:')} transferring pretrained weights from {pretrained_path}")
            ckpt_model, _ = load_checkpoint(pretrained_path)
            model.load(ckpt_model, verbose=verbose)
        else:
            LOGGER.warning(f"{colorstr('hybrid:')} no pretrained weights, training from scratch")
        return model
