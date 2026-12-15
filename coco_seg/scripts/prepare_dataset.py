#!/usr/bin/env python
"""把 COCO2017 的实例标注转换成 YOLO 检测标签，并生成 data.yaml。

用法::

    python scripts/prepare_dataset.py --coco-root datasets/coco
    python scripts/prepare_dataset.py --coco-root datasets/coco --splits val2017 --limit 200
    python scripts/prepare_dataset.py --coco-root datasets/coco --preview 4

产物::

    <coco-root>/labels/train2017/*.txt     # 每行 "cls cx cy w h"（归一化）
    <coco-root>/labels/val2017/*.txt
    configs/coco2017-det.yaml              # 供 train.py --data 使用
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cocodet.constants import COCO80_NAMES  # noqa: E402
from cocodet.convert import convert_split  # noqa: E402
from cocodet.dataset import (  # noqa: E402
    IMAGE_SUFFIXES,
    annotation_file,
    build_data_yaml,
    dataset_stats,
    ensure_image_layout,
    format_stats,
    image_dir,
    label_dir,
    list_files,
)
from cocodet.utils import dump_json, ensure_dir, get_logger  # noqa: E402

logger = get_logger("prepare")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="COCO2017 实例标注 -> YOLO 目标检测标签",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--coco-root", default="datasets/coco", help="COCO 根目录")
    parser.add_argument(
        "--splits", nargs="+", default=["train2017", "val2017"], help="要转换的 split"
    )
    parser.add_argument("--out-yaml", default="configs/coco2017-det.yaml", help="输出的数据集 YAML")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的标签")
    parser.add_argument("--limit", type=int, default=None, help="每个 split 只转换前 N 张（调试用）")
    parser.add_argument(
        "--no-link",
        action="store_true",
        help="不自动创建 images/ 目录联接（默认会为 <root>/train2017 这种扁平结构建联接）",
    )
    parser.add_argument("--preview", type=int, default=0, help="额外保存 N 张 GT 框可视化预览图")
    parser.add_argument("--preview-dir", default="outputs/previews", help="预览图输出目录")
    parser.add_argument("--stats-json", default=None, help="把统计信息写入 JSON")
    return parser.parse_args(argv)


def class_color(cls_id: int) -> tuple[int, int, int]:
    """固定的类别颜色（BGR），仅用于预览图。"""
    hue = (cls_id * 0.61803398875) % 1.0
    hsv = np.uint8([[[int(hue * 179), 200, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw_ground_truth(
    image: np.ndarray,
    lines: list[str],
    names: list[str] = COCO80_NAMES,
) -> np.ndarray:
    """在图上画出大图 GT 框和类别名（用于检查标签是否正确）。"""
    height, width = image.shape[:2]
    canvas = image.copy()
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        x1 = int(round((cx - bw / 2) * width))
        y1 = int(round((cy - bh / 2) * height))
        x2 = int(round((cx + bw / 2) * width))
        y2 = int(round((cy + bh / 2) * height))
        color = class_color(cls_id)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = names[cls_id] if 0 <= cls_id < len(names) else str(cls_id)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y1, th + 4)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(
            canvas, label, (x1 + 2, ty - 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return canvas


def save_previews(root: Path, split: str, out_dir: Path, count: int) -> int:
    """保存若干张 "GT 框可视化" 预览图。"""
    images = list_files(image_dir(root, split), IMAGE_SUFFIXES)[:count]
    ensure_dir(out_dir)
    saved = 0
    for img_path in images:
        label_path = label_dir(root, split) / f"{img_path.stem}.txt"
        if not label_path.is_file():
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        lines = [ln for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        vis = draw_ground_truth(image, lines)
        out_path = out_dir / f"{split}_{img_path.stem}_preview.jpg"
        cv2.imwrite(str(out_path), vis)
        logger.info("预览图: %s（%d 个框）", out_path, len(lines))
        saved += 1
    return saved


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.coco_root).expanduser().resolve()
    if not root.is_dir():
        logger.error("COCO 根目录不存在: %s（先运行 scripts/download_coco2017.py）", root)
        return 2

    ensure_image_layout(root, args.splits, link=not args.no_link)

    summaries: dict[str, dict] = {}
    for split in args.splits:
        ann_path = annotation_file(root, split)
        if not ann_path.is_file():
            logger.error("缺少标注文件: %s", ann_path)
            return 2
        logger.info("=" * 60)
        logger.info("转换 %s", split)
        stats = convert_split(
            annotation_json=ann_path,
            output_label_dir=label_dir(root, split),
            split=split,
            overwrite=args.overwrite,
            limit=args.limit,
        )
        summary = stats.as_dict()
        summaries[split] = summary
        logger.info(
            "%s: 写入 %s 个标签文件（跳过已存在 %s，空标签 %s），共 %s 个目标，平均 %.1f 个/图",
            split,
            f"{summary['written']:,}",
            f"{summary['skipped_existing']:,}",
            f"{summary['empty_labels']:,}",
            f"{summary['objects']:,}",
            summary["objects_per_image"],
        )
        logger.info(
            "跳过: crowd %s 个, 未映射类别 %s 个, 无效框 %s 个",
            summary["skipped_crowd"], summary["skipped_unmapped"], summary["skipped_invalid"],
        )
        for row in summary["top_classes"]:
            logger.info(
                "  目标最多: %-16s %10s 个  %6.2f%%",
                row["name"], f"{row['objects']:,}", row["ratio"] * 100,
            )
        if summary["written"] == 0:
            logger.warning(
                "%s: 本次没有写入新标签（全部已存在），上面的统计仅覆盖本次写入的图片；"
                "如需重建请加 --overwrite", split,
            )

    yaml_path = build_data_yaml(root, args.out_yaml)
    logger.info("=" * 60)
    logger.info("数据集 YAML: %s", yaml_path)

    stats = dataset_stats(root, args.splits)
    logger.info("数据集统计:\n%s", format_stats(stats))
    for split, item in stats.items():
        if item["missing_labels"]:
            logger.warning(
                "%s 有 %s 张图片缺少标签文件（训练时会被当作纯背景图）",
                split, item["missing_labels"],
            )

    if args.stats_json:
        dump_json(
            {
                "coco_root": str(root),
                "data_yaml": str(Path(args.out_yaml).resolve()),
                "conversion": summaries,
                "dataset": stats,
            },
            args.stats_json,
        )
        logger.info("统计已写入: %s", Path(args.stats_json).resolve())

    if args.preview > 0:
        preview_split = args.splits[-1]
        saved = save_previews(root, preview_split, Path(args.preview_dir), args.preview)
        logger.info("已保存 %d 张预览图到 %s", saved, Path(args.preview_dir).resolve())

    logger.info("下一步: python scripts/train.py --data %s", Path(args.out_yaml).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
