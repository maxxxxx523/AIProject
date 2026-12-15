# -*- coding: utf-8 -*-
"""YOLO26 + Transformer 语义分割模型（YOLO26-SemTR）的构建。

与 Ultralytics 原生模型的关系
-----------------------------
完全兼容 Ultralytics 的 ``semantic`` 任务流水线（``SemanticSegmentationTrainer`` /
``SemanticSegmentationValidator`` / ``SemanticSegmentationPredictor`` /
``SemanticDataset`` / ``SemanticSegmentationLoss``）：

* 继承 :class:`ultralytics.nn.tasks.SemanticSegmentationModel`（mIoU 评估、CE+Dice 损失、
  多尺度输入 letterbox 等全部复用官方实现）；
* 网络结构由 YAML 描述（``configs/yolo26_sem_tr.yaml``），本文件提供一个精简版
  ``parse_model``，支持 width/depth/max_channels 缩放，并注册了自定义层
  :class:`~hybrid.transformer.AIFI`、:class:`~hybrid.transformer.C2TF`、
  :class:`~hybrid.transformer.TCFM`；
* 权重迁移采用 "同名 + 同形状" 匹配，``yolo26n.pt`` 的**主干与颈部卷积权重可无损加载**，
  只有新增的 Transformer 层和语义分割头随机初始化。

拓扑结构（YAML 中的层号）
-------------------------
::

    0-10   YOLO26 backbone : Conv/C3k2 x4 -> SPPF -> C2PSA          (P3/P4/P5)
    11-16  FPN 颈部        : 与官方 yolo26-sem.yaml 完全一致（可迁移权重）
    17     AIFI            : P5 全局自注意力（整图上下文）
    18     C2TF(P3)        : P3 窗口自注意力（高分辨率局部建模）
    19     C2TF(P4)        : P4 窗口自注意力
    20     TCFM            : P4(query) × P5(key/value) 跨尺度上下文融合
    21     SemanticSegment : 语义分割头（P3 + 融合后的 P4，stride-8 逐像素分类）

为什么这样设计：
  * 语义分割的输出是**逐像素类别**，最怕"局部卷积看不到全局"以及"深层语义在
    上采样中丢失"。AIFI 让 P5 具备整图感受野，TCFM 再把这份全局上下文以跨注意力
    的方式注入 P4，最后与 P3 的细节特征一起送入分割头；
  * Transformer 层全部放在 neck 末尾（17-20），使 0-16 层与官方权重逐层对齐，
    预训练卷积权重可以精确迁移，只需学习新增的 ~1M 参数；
  * 所有融合层保持通道不变，P3/P4 的通道数与原模型一致，分割头可直接复用。
"""

from __future__ import annotations

import ast
import copy
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ultralytics.cfg import IterableSimpleNamespace
from ultralytics.nn.modules import C2PSA, C3k2, Concat, Conv, SPPF, SemanticSegment
from ultralytics.nn.tasks import SemanticSegmentationModel, guess_model_scale
from ultralytics.utils import DEFAULT_CFG_DICT, LOGGER, YAML, colorstr
from ultralytics.utils.torch_utils import initialize_weights

from .transformer import AIFI, C2TF, TCFM, WindowTransformerLayer

__all__ = ["YOLO26SemTransformer", "parse_hybrid_model", "PROJECT_ROOT"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: 支持在 YAML 中使用的模块（转成类对象）
_MODULE_TABLE: dict[str, type[nn.Module]] = {
    "Conv": Conv,
    "C3k2": C3k2,
    "SPPF": SPPF,
    "C2PSA": C2PSA,
    "Concat": Concat,
    "SemanticSegment": SemanticSegment,
    "AIFI": AIFI,
    "C2TF": C2TF,
    "TCFM": TCFM,
    "WindowTransformerLayer": WindowTransformerLayer,
}

#: 第一个参数是输出通道、需要做 width 缩放的模块
_WIDTH_MODULES = (Conv, C3k2, SPPF, C2PSA)
#: 第二个参数支持 repeats（depth 缩放）的模块
_REPEAT_MODULES = (C3k2, C2PSA)
#: 通道保持不变的 Transformer 模块（不参与 width 缩放）
_CHANNEL_PRESERVING = (AIFI, C2TF, WindowTransformerLayer)


def _literal(value: Any, nc: int | None = None) -> Any:
    """把 YAML 中的字符串参数解析成 Python 字面量（``"None"`` -> ``None``，``"2.0"`` -> ``2.0``）。"""
    if not isinstance(value, str):
        return value
    if value == "nc":
        return nc
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _resolve_module(name: str) -> type[nn.Module]:
    """把 YAML 中的模块名解析成类对象（支持 ``nn.Upsample`` 这类 torch 内置层）。"""
    if name.startswith("nn."):
        return getattr(nn, name[3:])
    if name not in _MODULE_TABLE:
        raise ValueError(f"未知模块 '{name}'，当前支持的模块: {sorted(_MODULE_TABLE)} 或 nn.*")
    return _MODULE_TABLE[name]


def _make_divisible(x: float, divisor: int = 8) -> int:
    """向上取整到 divisor 的倍数（与 Ultralytics 保持一致）。"""
    return int(math.ceil(x / divisor) * divisor)


def _scaled_channels(c: int, width: float, max_channels: float) -> int:
    """宽/窄模型通道缩放：``make_divisible(min(c, max_channels) * width, 8)``。"""
    return max(8, _make_divisible(min(c, max_channels) * width, 8))


def load_model_cfg(cfg: str | Path | dict) -> dict:
    """读取模型配置：支持 dict、绝对/相对路径，找不到时回退到项目根目录。"""
    if isinstance(cfg, dict):
        return copy.deepcopy(cfg)

    path = Path(cfg)
    if not path.is_absolute() and not path.exists():
        alt = PROJECT_ROOT / path
        if alt.exists():
            path = alt
    if not path.exists():
        raise FileNotFoundError(f"找不到模型配置文件: {cfg}\n（已尝试当前目录与项目根目录 {PROJECT_ROOT}）")

    d = YAML.load(path)
    d.setdefault("yaml_file", str(path))
    if not d.get("scale"):
        d["scale"] = guess_model_scale(path)  # yolo26n_sem_tr.yaml -> "n"
    return d


def parse_hybrid_model(
    d: dict[str, Any],
    ch: int = 3,
    nc: int | None = None,
    verbose: bool = True,
) -> tuple[nn.Sequential, list[int]]:
    """把 YAML 描述解析成 ``nn.Sequential`` 网络（Ultralytics ``parse_model`` 的精简兼容版）。

    在官方语义之外额外支持三类自定义层：

    * ``AIFI`` / ``C2TF`` / ``WindowTransformerLayer``：通道保持，args = ``[c1, *args]``；
    * ``TCFM``：双输入（query 尺度 + 上下文尺度），args = ``[c1, c2, *args]``；
    * ``SemanticSegment``：args = ``[nc, [各输入层通道]]``。

    Args:
        d: 模型配置字典（含 ``backbone`` / ``head``）。
        ch: 输入图像通道数。
        nc: 类别数，覆盖 YAML 中的 ``nc``。
        verbose: 是否打印逐层结构表。

    Returns:
        (model, save)：网络与需要缓存输出的层索引列表。
    """
    scales = d.get("scales")
    scale = d.get("scale") or "n"
    if scales:
        if scale not in scales:
            scale = next(iter(scales))
        depth, width, max_channels = scales[scale]
    else:
        depth = d.get("depth_multiple", 1.0)
        width = d.get("width_multiple", 1.0)
        max_channels = float("inf")

    nc = nc or d.get("nc") or 21

    if verbose:
        LOGGER.info(
            f"{colorstr('hybrid:')} YOLO26-SemTR scale='{scale}' depth={depth} width={width} "
            f"max_channels={max_channels} nc={nc}"
        )
        LOGGER.info(f"\n{'':>3}{'from':>12}{'n':>3}{'params':>10}  {'module':<40}{'arguments':<38}")

    ch_list = [ch]
    layers: list[nn.Module] = []
    save: list[int] = []

    blocks = d["backbone"] + d["head"]
    for i, (f, n, m, args) in enumerate(blocks):
        module = _resolve_module(m)
        args = [_literal(a, nc) for a in args]
        n = max(round(n * depth), 1) if n > 1 else n

        if module is TCFM:
            # 双输入：f = [query 层, 上下文层]
            c2 = ch_list[f[0]]
            args = [ch_list[f[0]], ch_list[f[1]], *args]
        elif module is SemanticSegment:
            c2 = nc
            args = [nc, [ch_list[x] for x in f]]
        elif module in _CHANNEL_PRESERVING:
            c1 = ch_list[f] if isinstance(f, int) else ch_list[f[0]]
            c2 = c1
            if module is C2TF:
                args[0] = max(round(args[0] * depth), 1)  # 内部 Transformer 层数随 depth 缩放
            args = [c1, *args]
        elif module in _WIDTH_MODULES:
            c1 = ch_list[f]
            c2 = _scaled_channels(args[0], width, max_channels)
            args = [c1, c2, *args[1:]]
            if module in _REPEAT_MODULES:
                args.insert(2, n)
                n = 1
            if module is C3k2 and scale in "mlx":
                args[3] = True  # 大模型使用 c3k=True
        elif module is Concat:
            c2 = sum(ch_list[x] for x in f)
        else:  # nn.Upsample 等其他层：通道保持不变
            c2 = ch_list[f]

        layer = nn.Sequential(*(module(*args) for _ in range(n))) if n > 1 else module(*args)
        layer.np = sum(x.numel() for x in layer.parameters())
        layer.i, layer.f, layer.type = i, f, str(module)[8:-2].replace("__main__.", "")
        if verbose:
            LOGGER.info(f"{i:>3}{f!s:>12}{n:>3}{layer.np:>10.0f}  {layer.type:<40}{str(args):<38}")

        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(layer)
        if i == 0:
            ch_list = []
        ch_list.append(c2)

    return nn.Sequential(*layers), sorted(set(save))


class YOLO26SemTransformer(SemanticSegmentationModel):
    """YOLO26 backbone/neck + Transformer 融合层的语义分割模型。

    可直接用于 Ultralytics 的完整训练链路::

        >>> from hybrid import YOLO26Seg
        >>> model = YOLO26Seg("configs/yolo26_sem_tr.yaml")
        >>> model.train(data="datasets/VOC2012_seg/data.yaml", epochs=80)

    或在 Python 中单独构建（不经过训练器）::

        >>> from hybrid import YOLO26SemTransformer
        >>> net = YOLO26SemTransformer("configs/yolo26_sem_tr.yaml", nc=21)
        >>> logits = net.predict(torch.zeros(1, 3, 640, 640))   # (1, 21, 80, 80)
    """

    task = "semantic"

    def __init__(
        self,
        cfg: str | Path | dict = "configs/yolo26_sem_tr.yaml",
        ch: int = 3,
        nc: int | None = None,
        verbose: bool = True,
    ):
        """构建混合语义分割模型。

        Args:
            cfg: YAML 路径或配置字典。
            ch: 输入通道数。
            nc: 类别数（覆盖 YAML）。
            verbose: 是否打印结构摘要。
        """
        nn.Module.__init__(self)  # 跳过 SemanticSegmentationModel.__init__ 中官方的 parse_model

        self.yaml = load_model_cfg(cfg)
        if nc is not None and nc != self.yaml.get("nc"):
            self.yaml["nc"] = nc
        self.yaml["channels"] = ch
        self.nc = int(self.yaml["nc"])
        self.yaml.setdefault("scale", "n")

        self.model, self.save = parse_hybrid_model(self.yaml, ch=ch, nc=self.nc, verbose=verbose)
        self.names = {i: f"class{i}" for i in range(self.nc)}
        self.inplace = True
        self.task = "semantic"
        # 损失函数 (SemanticSegmentationLoss) 会读取 model.args / model.class_weights，
        # 训练时 trainer 会用真实参数覆盖。
        self.args = IterableSimpleNamespace(**DEFAULT_CFG_DICT)

        self._compute_stride(ch)
        initialize_weights(self)
        if verbose:
            self.info()

    # ------------------------------------------------------------------
    # 步长推断（letterbox 需要，与官方 SemanticSegmentationModel 一致）
    # ------------------------------------------------------------------
    def _compute_stride(self, ch: int) -> None:
        """用 256×256 的虚拟输入跑一遍网络，取最深层特征图对应的步长。"""
        s = 256
        min_h = [s]

        def _record(_module, _inputs, out):
            if isinstance(out, torch.Tensor) and out.ndim == 4:
                min_h[0] = min(min_h[0], out.shape[-2])

        head = self.model[-1]
        head.training = True  # 训练模式下分割头返回 (main, aux)，均为张量
        hooks = [layer.register_forward_hook(_record) for layer in self.model]
        self.model.eval()
        try:
            with torch.no_grad():
                self.forward(torch.zeros(1, ch, s, s))
        finally:
            for h in hooks:
                h.remove()

        stride = torch.tensor([s / min_h[0]], dtype=torch.float32)
        head.stride = stride.repeat(head.nl)
        self.stride = stride
        self.model.train()

    # ------------------------------------------------------------------
    # 预训练权重迁移
    # ------------------------------------------------------------------
    def load(self, weights, verbose: bool = True):
        """加载预训练权重（严格按 "同名 + 同形状" 匹配）。

        与 Ultralytics 默认的 ``intersect_dicts``（顺序匹配）不同，这里用完整键名匹配：
        本模型的 0-16 层与 ``yolo26n.pt`` 主干/腹部完全一致，可以全部迁移；
        17-21 层（Transformer 融合层 + 语义分割头）键名/形状不同，自动跳过。

        Args:
            weights: 模型实例或 checkpoint 字典。
            verbose: 是否打印迁移统计。
        """
        model = weights["model"] if isinstance(weights, dict) else weights
        src = model.float().state_dict()
        dst = self.state_dict()

        matched = {k: v for k, v in src.items() if k in dst and dst[k].shape == v.shape}
        missing, _ = self.load_state_dict(matched, strict=False)

        if verbose:
            n, total = len(matched), len(dst)
            LOGGER.info(
                f"{colorstr('hybrid:')} transferred {n}/{total} tensors ({n / max(total, 1):.1%}) "
                f"from pretrained weights, {len(missing)} tensors keep random init"
            )
            new_params = sum(dst[k].numel() for k in missing)
            LOGGER.info(
                f"{colorstr('hybrid:')} newly initialized parameters: {new_params:,} "
                f"(transformer fusion layers + semantic head)"
            )
        return self
