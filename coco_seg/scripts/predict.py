#!/usr/bin/env python
"""用训练好的 YOLO26s 检测模型做预测，并导出多种结果。

用法::

    python scripts/predict.py --weights runs/detect/coco2017_yolo26s/weights/best.pt \
        --source datasets/coco/images/val2017 --limit 20

    python scripts/predict.py --source my.jpg --conf 0.4 --classes 0 2 5

每张图输出（可用 --no-* 关闭）::

    <out>/plot/<name>.jpg     # 带框的可视化结果
    <out>/labels/<name>.txt   # YOLO 格式: cls cx cy w h conf
    <out>/predictions.json    # 所有检测框的详细信息
    <out>/summary.json        # 每张图 / 全量的类别计数
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cocodet.constants import COCO80_NAMES  # noqa: E402
from cocodet.model import load_model  # noqa: E402
from cocodet.results import count_by_class, detections_to_records, save_yolo_labels  # noqa: E402
from cocodet.utils import dump_json, ensure_dir, get_logger, iter_images  # noqa: E402

logger = get_logger("predict")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLO26s 目标检测预测",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--weights",
        default="runs/detect/coco2017_yolo26s/weights/best.pt",
        help="训练得到的 best.pt",
    )
    parser.add_argument("--source", required=True, help="图片、图片目录或 glob 通配符")
    parser.add_argument("--out-dir", default="outputs/predict", help="输出目录")
    parser.add_argument("--imgsz", type=int, default=640, help="推理分辨率（32 的倍数）")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS 的 IoU 阈值")
    parser.add_argument("--max-det", type=int, default=300, help="每张图最多保留的检测框")
    parser.add_argument(
        "--classes", nargs="+", type=int, default=None, help="只保留这些类别 id（0~79）"
    )
    parser.add_argument("--device", default=None, help="如 0 / cpu，默认自动")
    parser.add_argument("--half", action="store_true", help="FP16 推理（需 GPU）")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 张")
    parser.add_argument("--no-plot", action="store_true", help="不保存可视化图")
    parser.add_argument("--no-txt", action="store_true", help="不保存 YOLO 格式 txt")
    parser.add_argument("--summary", default="summary.json", help="统计文件名，空字符串表示不保存")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    weights = Path(args.weights)
    if not weights.is_file():
        logger.error("找不到权重文件: %s（先运行 scripts/train.py）", weights)
        return 2

    images = iter_images(args.source)
    if args.limit:
        images = images[: args.limit]
    if not images:
        logger.error("--source 未匹配到图片: %s", args.source)
        return 2
    logger.info("共 %d 张图，权重: %s", len(images), weights)

    out_dir = ensure_dir(args.out_dir)
    plot_dir = ensure_dir(out_dir / "plot")
    txt_dir = ensure_dir(out_dir / "labels")

    model = load_model(weights, task="detect", allow_scratch_fallback=False)
    predict_kwargs = {
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "stream": True,
        "verbose": False,
        "save": False,
    }
    if args.classes:
        predict_kwargs["classes"] = args.classes
    if args.device is not None:
        predict_kwargs["device"] = args.device
    if args.half:
        predict_kwargs["half"] = True

    results = model.predict(source=[str(p) for p in images], **predict_kwargs)

    all_records: list[dict] = []
    per_image: list[dict] = []

    for result in tqdm(results, total=len(images), desc="predict", unit="img"):
        if getattr(result, "boxes", None) is None:
            logger.error("模型没有输出 boxes，请确认使用的是检测权重（yolo26s.pt）")
            return 3

        source_path = Path(str(result.path))
        stem = source_path.stem
        records = detections_to_records(result, COCO80_NAMES)

        if not args.no_txt:
            save_yolo_labels(result, txt_dir / f"{stem}.txt")
        if not args.no_plot:
            plotted = result.plot()  # BGR ndarray
            cv2.imwrite(str(plot_dir / f"{stem}.jpg"), plotted)

        counts = count_by_class(records)
        logger.info(
            "%s (%dx%d): %d 个目标%s",
            source_path.name, result.orig_shape[1], result.orig_shape[0], len(records),
            ("  " + ", ".join(f"{k}×{v}" for k, v in list(counts.items())[:4])) if counts else "",
        )
        for record in records:
            record["image"] = source_path.name
        all_records.extend(records)
        per_image.append(
            {
                "image": str(source_path),
                "width": int(result.orig_shape[1]),
                "height": int(result.orig_shape[0]),
                "num_detections": len(records),
                "counts": counts,
            }
        )

    dump_json(all_records, out_dir / "predictions.json")
    if args.summary:
        dump_json(
            {
                "weights": str(weights.resolve()),
                "source": str(args.source),
                "conf": args.conf,
                "iou": args.iou,
                "num_images": len(per_image),
                "num_detections": len(all_records),
                "class_counts": count_by_class(all_records),
                "images": per_image,
            },
            out_dir / args.summary,
        )

    logger.info("完成，结果保存在: %s", out_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
