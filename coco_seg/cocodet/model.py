"""YOLO26s 目标检测模型加载。

``yolo26s.pt`` 是 COCO 80 类检测预训练权重；若下载失败（离线 / 资产不可用），
可退回用 ``yolo26s.yaml`` 从随机初始化开始训练。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .utils import get_logger

logger = get_logger("cocodet.model")

TASK = "detect"
DEFAULT_WEIGHTS = "yolo26s.pt"
SCRATCH_CFG = "yolo26s.yaml"


def load_model(
    weights: str | Path = DEFAULT_WEIGHTS,
    task: str = TASK,
    allow_scratch_fallback: bool = True,
) -> Any:
    """加载 Ultralytics YOLO 检测模型。

    Args:
        weights: ``.pt`` 权重或 ``.yaml`` 结构文件；也可以是本地路径。
        task: 固定为 ``"detect"``。
        allow_scratch_fallback: 仅当 ``weights`` 是不带目录的官方资产名（如
            ``yolo26s.pt``）且加载失败时，自动改用同名 ``.yaml`` 从零训练。

    Returns:
        ``ultralytics.YOLO`` 实例
    """
    from ultralytics import YOLO

    weights = str(weights)
    path = Path(weights)
    is_bare_asset = not path.is_absolute() and len(path.parts) == 1
    try:
        return YOLO(weights, task=task)
    except Exception as exc:  # noqa: BLE001 - 下载失败、文件损坏等都走兜底
        if not (allow_scratch_fallback and is_bare_asset and path.suffix == ".pt"):
            raise
        logger.warning(
            "加载 %s 失败（%s: %s），改为使用 %s 从零训练。",
            weights, type(exc).__name__, exc, SCRATCH_CFG,
        )
        return YOLO(SCRATCH_CFG, task=task)
