"""预测结果导出：YOLO txt、JSON 记录、类别统计。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .constants import COCO80_NAMES


def _to_numpy(value: Any) -> np.ndarray:
    """兼容 torch.Tensor 与 numpy.ndarray。"""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def detections_to_records(
    result: Any,
    names: Sequence[str] = COCO80_NAMES,
    decimals: int = 4,
) -> list[dict[str, Any]]:
    """把一张图的 ``Results.boxes`` 转成可 JSON 序列化的记录列表。"""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy = _to_numpy(boxes.xyxy).astype(float)
    conf = _to_numpy(boxes.conf).astype(float)
    cls = _to_numpy(boxes.cls).astype(int)
    height, width = result.orig_shape

    records: list[dict[str, Any]] = []
    for (x1, y1, x2, y2), score, cls_id in zip(xyxy, conf, cls):
        bw, bh = max(x2 - x1, 0.0), max(y2 - y1, 0.0)
        records.append(
            {
                "class_id": int(cls_id),
                "class_name": names[cls_id] if 0 <= cls_id < len(names) else str(cls_id),
                "confidence": round(float(score), decimals),
                "xyxy": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                "yolo": [  # cx, cy, w, h（归一化）
                    round(float((x1 + x2) / 2.0 / width), decimals),
                    round(float((y1 + y2) / 2.0 / height), decimals),
                    round(float(bw / width), decimals),
                    round(float(bh / height), decimals),
                ],
            }
        )
    return records


def save_yolo_labels(
    result: Any,
    path: str | Path,
    with_confidence: bool = True,
) -> Path:
    """把一张图的检测结果写成 YOLO txt（``cls cx cy w h [conf]``）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        path.write_text("", encoding="utf-8")
        return path

    xywhn = _to_numpy(boxes.xywhn).astype(float)
    conf = _to_numpy(boxes.conf).astype(float)
    cls = _to_numpy(boxes.cls).astype(int)

    lines = []
    for (cx, cy, bw, bh), score, cls_id in zip(xywhn, conf, cls):
        line = f"{int(cls_id)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        if with_confidence:
            line += f" {score:.6f}"
        lines.append(line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def count_by_class(
    records: list[dict[str, Any]],
    names: Sequence[str] = COCO80_NAMES,
) -> dict[str, int]:
    """统计一个 split 内每类的检测框数量（按数量降序）。"""
    counts: dict[str, int] = {}
    for record in records:
        counts[record["class_name"]] = counts.get(record["class_name"], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))
