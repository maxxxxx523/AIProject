#!/usr/bin/env python
"""在 COCO2017 val 上评估 YOLO26s 检测模型（mAP50 / mAP50-95）。

底层直接调用 Ultralytics 的 ``DetectionValidator``，输出与 ``yolo val`` 完全一致，
额外把指标存成 JSON。

用法::

    python scripts/validate.py \
        --weights runs/detect/coco2017_yolo26s/weights/best.pt \
        --data configs/coco2017-det.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cocodet.model import load_model  # noqa: E402
from cocodet.utils import dump_json, get_logger, load_yaml  # noqa: E402

logger = get_logger("validate")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLO26s 目标检测评估（mAP）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--weights",
        default="runs/detect/coco2017_yolo26s/weights/best.pt",
        help="训练得到的 best.pt",
    )
    parser.add_argument("--data", default="configs/coco2017-det.yaml", help="数据集 YAML")
    parser.add_argument(
        "--split",
        default="val",
        help="数据集 YAML 中的键名（val / test），不是目录名",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.001, help="评估用的置信度下限")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS 的 IoU 阈值")
    parser.add_argument("--device", default=None, help="如 0 / cpu")
    parser.add_argument("--project", default="runs/detect", help="输出目录")
    parser.add_argument("--name", default="val", help="实验名")
    parser.add_argument("--out-json", default=None, help="指标 JSON 路径")
    parser.add_argument("--no-plots", action="store_true", help="不画 PR 曲线/混淆矩阵")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    weights = Path(args.weights)
    data = Path(args.data)
    if not weights.is_file():
        logger.error("找不到权重文件: %s", weights)
        return 2
    if not data.is_file():
        logger.error("找不到数据集 YAML: %s（先运行 scripts/prepare_dataset.py）", data)
        return 2

    data_cfg = load_yaml(data)
    logger.info("数据集: %s (nc=%s)", data, data_cfg.get("nc"))

    model = load_model(weights, task="detect", allow_scratch_fallback=False)
    val_kwargs = {
        "data": data.resolve().as_posix(),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "conf": args.conf,
        "iou": args.iou,
        "project": Path(args.project).expanduser().resolve().as_posix(),
        "name": args.name,
        "plots": not args.no_plots,
        "exist_ok": True,
    }
    if args.device is not None:
        val_kwargs["device"] = args.device

    metrics = model.val(**val_kwargs)
    results = dict(getattr(metrics, "results_dict", {}) or {})

    logger.info("=" * 60)
    for key, value in results.items():
        logger.info("%-24s %.5f", key, float(value))

    # 每类 AP：只保留验证集 GT 中出现过的类（ap_class_index），避免打印 80 行 0
    per_class: dict[str, float] = {}
    box = getattr(metrics, "box", None)
    maps = getattr(box, "maps", None)
    class_index = getattr(box, "ap_class_index", None)
    if maps is not None and len(maps):
        names = getattr(metrics, "names", {}) or {}
        indices = class_index if class_index is not None and len(class_index) else range(len(maps))
        for idx in indices:
            per_class[names.get(int(idx), str(idx))] = round(float(maps[int(idx)]), 5)
        logger.info("每类 mAP50-95（前 10）:")
        for name, ap in list(sorted(per_class.items(), key=lambda kv: -kv[1]))[:10]:
            logger.info("  %-18s %.4f", name, ap)

    save_dir = Path(getattr(metrics, "save_dir", Path(args.project) / args.name))
    out_json = Path(args.out_json) if args.out_json else save_dir / "metrics.json"
    dump_json(
        {
            "weights": str(weights.resolve()),
            "data": str(data.resolve()),
            "split": args.split,
            "imgsz": args.imgsz,
            "metrics": {k: float(v) for k, v in results.items()},
            "per_class_ap": per_class,
        },
        out_json,
    )
    logger.info("指标已写入: %s", out_json.resolve())
    logger.info("可视化结果（PR 曲线、混淆矩阵、验证集预测图）见: %s", save_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
