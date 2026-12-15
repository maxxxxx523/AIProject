#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLO26 + Transformer 语义分割模型验证脚本（VOC2012 mIoU / 像素准确率）。

用法::

    python val.py                                            # 验证 best.pt
    python val.py --weights runs/semantic/yolo26semtr_voc/weights/best.pt --split val
    python val.py --batch 8 --device cpu --no-plots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hybrid import YOLO26Seg  # noqa: E402

DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "semantic" / "yolo26semtr_voc" / "weights" / "best.pt"
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "VOC2012_seg" / "data.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="验证 YOLO26 + Transformer 语义分割模型",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="权重 .pt")
    p.add_argument("--data", default=str(DEFAULT_DATA), help="语义分割数据集 YAML")
    p.add_argument("--split", default="val", choices=["train", "val"], help="使用哪个划分")
    p.add_argument("--imgsz", type=int, default=512, help="验证分辨率")
    p.add_argument("--batch", type=int, default=16, help="batch size")
    p.add_argument("--device", default="0", help="设备，如 0 / cpu")
    p.add_argument("--workers", type=int, default=8, help="DataLoader 线程数")
    p.add_argument("--project", default=str(PROJECT_ROOT / "runs" / "semantic"), help="输出根目录")
    p.add_argument("--name", default="val", help="本次输出子目录")
    p.add_argument(
        "--plots",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="生成混淆矩阵 / IoU 柱状图等图表",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = (PROJECT_ROOT / weights).resolve()
    if not weights.exists():
        print(f"[ERROR] 找不到权重文件 {weights}")
        print("        请先训练：python train.py")
        return 1
    data = Path(args.data)
    if not data.exists():
        print(f"[ERROR] 找不到数据集 {data}，请先运行 python scripts/prepare_voc_seg.py")
        return 1

    print(f"[info] 权重   : {weights}")
    print(f"[info] 数据集 : {data}  split={args.split}")

    model = YOLO26Seg(str(weights))
    metrics = model.val(
        data=str(data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        plots=args.plots,
        verbose=True,
    )

    print("\n" + "=" * 66)
    print(f"mIoU         : {metrics.miou:.4f}")
    print(f"pixel acc    : {metrics.pixel_accuracy:.4f}")
    print("-" * 66)
    print(f"{'类别':<16s}{'IoU':>10s}{'pixel acc':>12s}{'GT 像素数':>14s}")
    names = metrics.names
    for i in metrics.ap_class_index:  # 仅统计 GT 中出现过的类别
        print(
            f"{names[i]:<16s}{metrics.per_class_iou[i]:>10.4f}"
            f"{metrics.per_class_pixel_accuracy[i]:>12.4f}{int(metrics.nt_per_class[i]):>14,d}"
        )
    print("=" * 66)
    print(f"[done] 图表与结果目录: {Path(metrics.save_dir).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
