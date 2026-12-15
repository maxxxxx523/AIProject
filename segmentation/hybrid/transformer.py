# -*- coding: utf-8 -*-
"""Transformer 核心组件：YOLO26 + Transformer 混合检测器的构建模块。

本模块提供了一套轻量、即插即用的 Transformer 组件，用于和 YOLO26 的
CNN 主干/特征金字塔 (FPN-PAN) 融合，构成 "CNN 局部特征 + Transformer 全局建模"
的混合检测器（YOLO26-TR）。

组件一览
--------
positional_encoding_2d : 二维正弦-余弦位置编码（无需学习参数）
MultiheadAttention     : 多头自注意力，基于 PyTorch SDPA（支持 Flash-Attention）
MLP / ConvFFN          : 前馈网络；ConvFFN 额外引入 3x3 深度卷积以保留局部性
TransformerEncoderLayer: Pre-Norm 结构的 Transformer 编码层
AIFI                   : 全局（单尺度）注意力编码器，用于 P5 高层语义特征
WindowTransformerLayer : 窗口化自注意力层，用于 P3/P4 高分辨率特征（线性复杂度）
C2TF                   : CSP 卷积 + 窗口 Transformer 的混合块（可直接写入 YAML）

设计要点
--------
1. 所有模块 **保持通道数不变**（输入 C → 输出 C），因此可以像
   ``C3k2`` / ``C2PSA`` 一样直接插入 YOLO26 的 neck 中，不破坏原有的
   特征对齐与 Detect 头的输入通道。
2. P5 特征图分辨率低（640 输入时仅 20x20），使用全局注意力代价很小，
   可获得整图感受野；P3/P4 分辨率高，使用窗口注意力把复杂度从
   O(N^2) 降到 O(N * W^2)，避免显存与计算量爆炸。
3. 位置编码使用 2D 正余弦函数，不引入额外参数，可自适应任意输入分辨率。
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv

__all__ = [
    "positional_encoding_2d",
    "MultiheadAttention",
    "MLP",
    "ConvFFN",
    "TransformerEncoderLayer",
    "AIFI",
    "WindowTransformerLayer",
    "C2TF",
    "CrossAttention",
    "TCFM",
]


# --------------------------------------------------------------------------------------
# 位置编码
# --------------------------------------------------------------------------------------
def positional_encoding_2d(
    h: int,
    w: int,
    dim: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    temperature: float = 10000.0,
) -> torch.Tensor:
    """生成二维正弦-余弦位置编码。

    Args:
        h: 特征图高度。
        w: 特征图宽度。
        dim: 编码维度（需能被 4 整除），一般等于特征通道数。
        device: 目标设备。
        dtype: 目标数据类型。
        temperature: 频率衰减系数。

    Returns:
        (h*w, dim) 的位置编码，按行优先展开，可直接加到展平后的 token 上。
    """
    if dim % 4 != 0:
        raise ValueError(f"位置编码维度必须能被 4 整除，当前 dim={dim}")

    device = device if device is not None else torch.device("cpu")
    dtype = dtype if dtype is not None else torch.float32

    half = dim // 2  # 一半给 y，一半给 x
    d = half // 2  # 每个方向使用 d 个频率（sin/cos 各 d 个）
    omega = torch.arange(d, device=device, dtype=torch.float32) / d
    omega = 1.0 / (temperature**omega)  # (d,)

    # 归一化到 [0, 1]，使位置编码与输入分辨率无关
    grid_y = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32).unsqueeze(1)
    grid_x = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32).unsqueeze(1)

    pos_y = grid_y * omega  # (h, d)
    pos_x = grid_x * omega  # (w, d)

    enc_y = torch.cat([pos_y.sin(), pos_y.cos()], dim=1)  # (h, half)
    enc_x = torch.cat([pos_x.sin(), pos_x.cos()], dim=1)  # (w, half)

    pos = torch.cat(
        [enc_y.unsqueeze(1).expand(h, w, half), enc_x.unsqueeze(0).expand(h, w, half)],
        dim=-1,
    )  # (h, w, dim)
    return pos.reshape(h * w, dim).to(dtype)


@lru_cache(maxsize=64)
def _pe_cache(h: int, w: int, dim: int) -> torch.Tensor:
    """缓存 CPU 上的位置编码，避免每个 batch 重复计算。"""
    return positional_encoding_2d(h, w, dim)


def get_positional_encoding(h: int, w: int, dim: int, device, dtype) -> torch.Tensor:
    """取得 (h*w, dim) 位置编码并搬运到指定设备/精度。"""
    return _pe_cache(h, w, dim).to(device=device, dtype=dtype)


# --------------------------------------------------------------------------------------
# 注意力与前馈
# --------------------------------------------------------------------------------------
class MultiheadAttention(nn.Module):
    """多头自注意力（使用 ``F.scaled_dot_product_attention``，可用 Flash-Attention 加速）。"""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0, attn_drop: float = 0.0, qkv_bias: bool = True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim({dim}) 必须能被 num_heads({num_heads}) 整除")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)
        self.attn_drop = attn_drop

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, N, C)；pos: (N, C) 或 (B, N, C) 位置编码，会加到 q/k 上。"""
        b, n, c = x.shape
        if pos is not None:
            x = x + pos

        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # 每个 (B, H, N, hd)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop if self.training else 0.0,
            scale=self.head_dim**-0.5,
        )  # (B, H, N, hd)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class MLP(nn.Module):
    """标准两层前馈网络（Transformer 默认使用）。"""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, h: int = 0, w: int = 0) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class ConvFFN(nn.Module):
    """卷积前馈网络 (LeFF)：先做 3x3 深度卷积注入局部性，再升维-降维。

    相比纯 MLP 的 FFN，ConvFFN 在 token 之间引入局部空间交互，
    非常适合检测任务中 "相邻位置往往是同一物体" 的先验。
    """

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0, kernel_size: int = 3):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size, 1, kernel_size // 2, groups=dim, bias=True)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape
        shortcut = x
        # token -> 特征图 -> 深度卷积 -> token
        feat = x.transpose(1, 2).reshape(b, c, h, w)
        feat = self.dwconv(feat)
        x = feat.flatten(2).transpose(1, 2)  # (B, N, C)
        x = self.fc2(self.drop(self.act(self.fc1(x))))
        return self.drop(x + shortcut) if n == x.shape[1] else self.drop(x)


class TransformerEncoderLayer(nn.Module):
    """Pre-Norm Transformer 编码层：``x = x + MHA(LN(x)); x = x + FFN(LN(x))``。"""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        conv_ffn: bool = True,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiheadAttention(dim, num_heads, dropout=dropout, attn_drop=attn_drop)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = (
            ConvFFN(dim, hidden_dim, dropout=dropout) if conv_ffn else MLP(dim, hidden_dim, dropout=dropout)
        )
        self.conv_ffn = conv_ffn

    def forward(self, x: torch.Tensor, h: int, w: int, pos: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), pos)
        x = x + self.ffn(self.norm2(x), h, w)
        return x


# --------------------------------------------------------------------------------------
# 插入 YOLO26 neck 的两种融合块
# --------------------------------------------------------------------------------------
class AIFI(nn.Module):
    """Attention-based Intra-scale Feature Interaction（全局单尺度注意力编码器）。

    对单个尺度的特征图做全局自注意力（RT-DETR 中用于 P5）。本实现：
      * 通道保持 C -> C；
      * 2D 正余弦位置编码；
      * 可选 ``reduce`` 先做 stride 卷积降采样以进一步降低 token 数，
        计算后插值回原分辨率；
      * 带输入残差，便于插入已有的预训练网络中稳定训练。

    YAML 写法: ``[-1, 1, AIFI, [num_heads, depth, mlp_ratio, reduce]]``
    """

    def __init__(
        self,
        c1: int,
        num_heads: int = 8,
        depth: int = 1,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        reduce: int = 1,
        conv_ffn: bool = True,
    ):
        super().__init__()
        num_heads = _fit_heads(c1, num_heads)
        self.reduce = int(max(1, reduce))
        self.proj_in = Conv(c1, c1, k=3, s=self.reduce, p=1) if self.reduce > 1 else nn.Identity()
        self.blocks = nn.ModuleList(
            [TransformerEncoderLayer(c1, num_heads, mlp_ratio, dropout, conv_ffn) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(c1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h0, w0 = x.shape
        feat = self.proj_in(x)
        h, w = feat.shape[-2:]
        tokens = feat.flatten(2).transpose(1, 2)  # (B, h*w, C)
        pos = get_positional_encoding(h, w, c, tokens.device, tokens.dtype)
        for blk in self.blocks:
            tokens = blk(tokens, h, w, pos)
        tokens = self.norm(tokens)
        out = tokens.transpose(1, 2).reshape(b, c, h, w)
        if (h, w) != (h0, w0):
            out = F.interpolate(out, size=(h0, w0), mode="bilinear", align_corners=False)
        return x + out


# ------------------------------ 窗口化 Transformer ------------------------------
def window_partition(x: torch.Tensor, ws: int) -> torch.Tensor:
    """(B, H, W, C) -> (B*nh*nw, ws*ws, C)"""
    b, h, w, c = x.shape
    x = x.reshape(b, h // ws, ws, w // ws, ws, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, c)


def window_reverse(windows: torch.Tensor, ws: int, b: int, h: int, w: int) -> torch.Tensor:
    """(B*nh*nw, ws*ws, C) -> (B, H, W, C)"""
    c = windows.shape[-1]
    x = windows.reshape(b, h // ws, w // ws, ws, ws, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, c)


class WindowTransformerLayer(nn.Module):
    """窗口化自注意力层（Swin 式局部窗口），输入输出均为 (B, C, H, W)。

    把特征图切成互不重叠的 ws x ws 窗口，在每个窗口内部做自注意力，
    复杂度 O(H*W*ws^2) 而非 O((H*W)^2)，可直接作用于 P3/P4 高分辨率特征。

    YAML 中一般不单独使用，而是被 :class:`C2TF` 包裹。
    """

    def __init__(
        self,
        c1: int,
        num_heads: int = 4,
        window: int = 8,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        shortcut: bool = True,
        conv_ffn: bool = True,
    ):
        super().__init__()
        num_heads = _fit_heads(c1, num_heads)
        self.window = int(window)
        self.shortcut = shortcut
        self.blocks = nn.ModuleList(
            [TransformerEncoderLayer(c1, num_heads, mlp_ratio, dropout, conv_ffn)]
        )
        self.register_buffer(
            "pos",
            positional_encoding_2d(self.window, self.window, c1),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ws = min(self.window, h, w)  # 特征图比窗口还小时自适应
        ph, pw = (ws - h % ws) % ws, (ws - w % ws) % ws
        if ph or pw:
            x_pad = F.pad(x, (0, pw, 0, ph))
        else:
            x_pad = x
        hp, wp = x_pad.shape[-2:]

        tokens = window_partition(x_pad.permute(0, 2, 3, 1), ws)  # (B*nh*nw, ws*ws, C)
        pos = self.pos if ws == self.window else get_positional_encoding(ws, ws, c, x.device, tokens.dtype)
        pos = pos.unsqueeze(0).to(dtype=tokens.dtype)
        for blk in self.blocks:
            tokens = blk(tokens, ws, ws, pos)

        out = window_reverse(tokens, ws, b, hp, wp).permute(0, 3, 1, 2)  # (B, C, Hp, Wp)
        if ph or pw:
            out = out[:, :, :h, :w]
        return out + x if self.shortcut else out


class C2TF(nn.Module):
    """CSP + Transformer 混合块：卷积负责局部特征，窗口注意力负责长程依赖。

    结构（与 C3k2 相同的 CSP 两分支设计）::

        x -> Conv1x1 -> chunk -> [分支A: n x WindowTransformerLayer] --\\
                           \\-> [分支B: 恒等映射] --------------------- Concat -> Conv1x1 -> out

    YAML 写法: ``[-1, 1, C2TF, [blocks, num_heads, window, mlp_ratio]]``
    """

    def __init__(
        self,
        c1: int,
        blocks: int = 1,
        num_heads: int = 4,
        window: int = 8,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        shortcut: bool = True,
    ):
        super().__init__()
        c2 = c1  # 通道保持不变，便于直接插入 YOLO26 颈部
        self.cv1 = Conv(c1, 2 * c2, 1, 1)
        self.m = nn.Sequential(
            *[
                WindowTransformerLayer(c2, num_heads, window, mlp_ratio, dropout, shortcut)
                for _ in range(max(1, blocks))
            ]
        )
        self.cv2 = Conv(2 * c2, c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


def _fit_heads(dim: int, num_heads: int) -> int:
    """保证 num_heads 能整除通道数（自动向下取 2 的幂）。"""
    num_heads = max(1, int(num_heads))
    while dim % num_heads != 0 and num_heads > 1:
        num_heads //= 2
    return max(1, num_heads)


class CrossAttention(nn.Module):
    """跨注意力：query 来自一个尺度，key/value 来自另一个尺度（长度可不同）。"""

    def __init__(
        self,
        dim: int,
        dim_kv: int | None = None,
        num_heads: int = 8,
        dropout: float = 0.0,
        attn_drop: float = 0.0,
        qkv_bias: bool = True,
    ):
        super().__init__()
        dim_kv = dim_kv or dim
        num_heads = _fit_heads(dim, num_heads)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim_kv, 2 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)
        self.attn_drop = attn_drop

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor) -> torch.Tensor:
        """x_q: (B, Nq, C)；x_kv: (B, Nkv, C')；返回 (B, Nq, C)。"""
        b, nq, c = x_q.shape
        nkv = x_kv.shape[1]
        q = self.q(x_q).reshape(b, nq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k, v = self.kv(x_kv).reshape(b, nkv, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop if self.training else 0.0,
            scale=self.head_dim**-0.5,
        )
        out = out.transpose(1, 2).reshape(b, nq, c)
        return self.proj_drop(self.proj(out))


class TCFM(nn.Module):
    """Transformer Context Fusion Module —— 跨尺度上下文融合（语义分割专用）。

    语义分割最需要的是 **全局上下文**：P5（1/32）特征分辨率低但语义强，
    P4（1/16）分辨率较高但感受野有限。本模块把 P4 的每个像素作为 query，
    去 P5 的全局 token 里做跨注意力检索上下文，再用 ConvFFN 融合回 P4::

        P4 (B,128,40,40) ──► query ─┐
                                    ├─► CrossAttention ─► FFN ─► P4' (B,128,40,40)
        P5 (B,256,20,20) ──► key/value ┘

    YAML 写法: ``[[-1, 17], 1, TCFM, [num_heads, mlp_ratio]]``（第一个 from 是 query 尺度）
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        conv_ffn: bool = True,
    ):
        super().__init__()
        num_heads = _fit_heads(c1, num_heads)
        self.kv_proj = Conv(c2, c1, 1, 1) if c2 != c1 else nn.Identity()
        self.norm_q = nn.LayerNorm(c1)
        self.norm_kv = nn.LayerNorm(c1)
        self.attn = CrossAttention(c1, c1, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(c1)
        hidden = int(c1 * mlp_ratio)
        self.ffn = ConvFFN(c1, hidden, dropout=dropout) if conv_ffn else MLP(c1, hidden, dropout=dropout)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """x = [query 特征图, 上下文特征图]（通道数分别为 c1、c2）。"""
        q, ctx = x
        b, c, h, w = q.shape

        q_t = q.flatten(2).transpose(1, 2)  # (B, h*w, C)
        ctx = self.kv_proj(ctx)
        ctx_t = ctx.flatten(2).transpose(1, 2)  # (B, hc*wc, C)

        q_t = q_t + get_positional_encoding(h, w, c, q.device, q_t.dtype)
        ctx_t = ctx_t + get_positional_encoding(ctx.shape[-2], ctx.shape[-1], c, q.device, ctx_t.dtype)

        q_t = q_t + self.attn(self.norm_q(q_t), self.norm_kv(ctx_t))  # 跨尺度上下文注入
        q_t = q_t + self.ffn(self.norm2(q_t), h, w)  # 局部卷积前馈
        return q + q_t.transpose(1, 2).reshape(b, c, h, w)
