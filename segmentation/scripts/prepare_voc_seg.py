# -*- coding: utf-8 -*-
"""把 PASCAL VOC2012 转换成 YOLO 语义分割格式，并生成 data.yaml。

支持 **直接读取压缩包**（``.tar`` / ``.tar.gz`` / ``.tgz`` / ``.tar.bz2`` / ``.tar.xz``），
也支持已解压目录；不给 ``--source`` 时会自动在项目根目录 / ``datasets`` 下查找。

VOC2012 原始结构（压缩包内或解压后）::

    VOCdevkit/VOC2012/
        JPEGImages/           17125 张 jpg
        SegmentationClass/    2913 张 png（P 调色板模式，像素值即类别 id，255 为忽略/边界）
        ImageSets/Segmentation/{train,val}.txt   (1464 / 1449)

转换后（Ultralytics semantic 任务格式）::

    datasets/VOC2012_seg/
        images/train/*.jpg    指向 JPEGImages 的硬链接（不占额外磁盘）
        images/val/*.jpg
        masks/train/*.png     单通道（L 模式）类别索引图，255 = ignore
        masks/val/*.png
        data.yaml             nc=21，含 masks_dir: masks

说明
----
* 压缩包默认**按需解压**：只解压 ``ImageSets/Segmentation`` + ``SegmentationClass`` +
  划分中出现的 ``JPEGImages``，跳过 ``Annotations`` / ``SegmentationObject``，
  已存在的文件自动跳过（可断点续解，``--force-extract`` 强制覆盖）；
* VOC 的 SegmentationClass 是 **调色板（P）模式** PNG，直接用 cv2 读灰度会得到
  亮度值而不是类别 id，因此本脚本用 PIL 读出调色板索引后再另存为 L 模式灰度图；
* 类别 id 与 VOC 官方一致：0=background, 1=aeroplane, ..., 20=tvmonitor；
* 默认用硬链接建图，速度快且不占空间；跨盘或文件系统不支持时自动退化为复制。

用法::

    # 直接读压缩包（推荐）
    python scripts/prepare_voc_seg.py --source VOC2012.tar.gz
    python scripts/prepare_voc_seg.py --source datasets/VOCtrainval_11-May-2012.tar

    # 只解压、不转换
    python scripts/prepare_voc_seg.py --source VOC2012.tar.gz --extract-only

    # 不指定 --source：自动查找压缩包或已解压目录
    python scripts/prepare_voc_seg.py

    # 其他常用
    python scripts/prepare_voc_seg.py --limit 100       # 每个划分只取前 100 张（快速实验）
    python scripts/prepare_voc_seg.py --copy --clean    # 复制图片并重建输出目录
    python scripts/prepare_voc_seg.py --full-extract    # 整包解压（含 Annotations 等）
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from voc_archive import ensure_voc2012  # noqa: E402

IGNORE_INDEX = 255

#: VOC 语义分割的 21 个类别（与调色板索引一致）
VOC_SEG_CLASSES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PASCAL VOC2012 -> YOLO 语义分割格式",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",
        default="auto",
        help="VOC2012 数据源：压缩包(.tar/.tar.gz/.tgz/.tar.bz2/.tar.xz) 或已解压目录；auto=自动查找",
    )
    parser.add_argument(
        "--extract-dir",
        default=str(PROJECT_ROOT / "datasets"),
        help="压缩包解压目标目录",
    )
    parser.add_argument(
        "--full-extract",
        action="store_true",
        help="整包解压（默认只解压语义分割真正需要的文件）",
    )
    parser.add_argument("--force-extract", action="store_true", help="覆盖已解压的文件")
    parser.add_argument("--extract-only", action="store_true", help="只解压压缩包，不转换数据集")
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "datasets" / "VOC2012_seg"),
        help="输出目录（语义分割格式）",
    )
    parser.add_argument("--limit", type=int, default=0, help="每个划分最多使用多少张图（0=全部）")
    parser.add_argument("--copy", action="store_true", help="复制图片而不是创建硬链接")
    parser.add_argument("--clean", action="store_true", help="先删除已有的 images/masks 目录")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"], help="要生成的划分")
    return parser.parse_args(argv)


def read_split(split_file: Path) -> list[str]:
    """读取 ImageSets/Segmentation/*.txt，返回图片 id 列表。"""
    if not split_file.exists():
        raise FileNotFoundError(f"找不到划分文件: {split_file}")
    return [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_voc_mask(mask_file: Path) -> np.ndarray:
    """读取 VOC 调色板掩码，返回 (H, W) uint8 的类别索引图。

    VOC 的 png 是 P 模式（调色板），``np.array`` 直接得到索引值，无需做颜色映射；
    若文件本身已是 L/RGB 模式则做兼容处理。
    """
    with Image.open(mask_file) as im:
        if im.mode == "P":
            arr = np.array(im)
        elif im.mode == "L":
            arr = np.array(im)
        else:  # 兜底：RGB/RGBA -> 取调色板索引近似（VOC 不会走到这里）
            arr = np.array(im.convert("P"))
    arr = arr.astype(np.uint8, copy=False)
    arr[arr > 20] = IGNORE_INDEX  # 255 = 忽略/边界，其余非法值一并忽略
    return arr


def link_or_copy(src: Path, dst: Path, copy: bool = False) -> None:
    """优先创建硬链接（零拷贝），失败则退化为复制。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if not copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def write_data_yaml(out_dir: Path, splits: list[str]) -> Path:
    """生成语义分割数据集描述文件 data.yaml。"""
    lines = [
        "# PASCAL VOC2012 语义分割 -> YOLO (由 scripts/prepare_voc_seg.py 自动生成)",
        f"path: {out_dir.as_posix()}",
    ]
    for split in splits:
        lines.append(f"{split}: images/{split}")
    lines += [
        "masks_dir: masks # 掩码目录（与 images 同级，单通道 png，255 = ignore）",
        "",
        f"nc: {len(VOC_SEG_CLASSES)}",
        "names:",
    ]
    lines.extend(f"  {i}: {name}" for i, name in enumerate(VOC_SEG_CLASSES))
    lines.append("")
    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text("\n".join(lines), encoding="utf-8")
    return data_yaml


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # 1) 解析数据源：压缩包（.tar/.tar.gz/...）或已解压目录；必要时自动解压
    try:
        voc_root = ensure_voc2012(
            args.source,
            extract_root=args.extract_dir,
            splits=tuple(args.splits),
            full=args.full_extract,
            force=args.force_extract,
        )
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as err:
        print(f"[ERROR] {err}")
        print("        示例: python scripts/prepare_voc_seg.py --source VOC2012.tar.gz")
        return 1

    if args.extract_only:
        print(f"[ok] VOC2012 已就绪: {voc_root}")
        return 0

    out_dir = Path(args.out)
    if args.clean:
        for sub in ("images", "masks"):
            target = out_dir / sub
            if target.exists():
                shutil.rmtree(target)
                print(f"[clean] 已删除 {target}")

    print(f"[info] VOC 目录 : {voc_root}")
    print(f"[info] 输出目录 : {out_dir}")
    print(f"[info] 图片方式 : {'复制' if args.copy else '硬链接'}")

    seen: set[str] = set()
    pixel_counter: Counter[str] = Counter()
    image_counter: Counter[str] = Counter()
    total_pixels = 0
    ignore_pixels = 0
    summary: list[tuple[str, int]] = []

    for split in args.splits:
        ids = read_split(voc_root / "ImageSets" / "Segmentation" / f"{split}.txt")
        if args.limit > 0:
            ids = ids[: args.limit]

        n_img = 0
        for img_id in ids:
            if img_id in seen:  # train/val 互斥保护
                continue
            img_src = voc_root / "JPEGImages" / f"{img_id}.jpg"
            mask_src = voc_root / "SegmentationClass" / f"{img_id}.png"
            if not (img_src.exists() and mask_src.exists()):
                print(f"[warn] 缺少文件，跳过: {img_id}")
                continue
            seen.add(img_id)

            mask = load_voc_mask(mask_src)
            with Image.open(img_src) as im:
                if im.size != (mask.shape[1], mask.shape[0]):  # (W,H) 与 (H,W) 对齐
                    mask = np.array(Image.fromarray(mask).resize(im.size, Image.NEAREST))
                    print(f"[warn] 掩码尺寸与图片不一致，已最近邻缩放: {img_id}")

            link_or_copy(img_src, out_dir / "images" / split / f"{img_id}.jpg", copy=args.copy)
            mask_dst = out_dir / "masks" / split / f"{img_id}.png"
            mask_dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(mask_dst)

            total_pixels += mask.size
            ignore_pixels += int((mask == IGNORE_INDEX).sum())
            counts = np.bincount(mask[mask < len(VOC_SEG_CLASSES)], minlength=len(VOC_SEG_CLASSES))
            for cid, cnt in enumerate(counts):
                pixel_counter[VOC_SEG_CLASSES[cid]] += int(cnt)
                if cnt > 0:
                    image_counter[VOC_SEG_CLASSES[cid]] += 1
            n_img += 1

        summary.append((split, n_img))
        print(f"[done] {split:5s}: {n_img:5d} 张图片")

    data_yaml = write_data_yaml(out_dir, args.splits)

    print("-" * 66)
    print(f"总图片数   : {sum(s[1] for s in summary)}")
    print(f"总像素数   : {total_pixels:,}（其中 ignore/边界 {ignore_pixels:,}，"
          f"占 {ignore_pixels / max(total_pixels, 1):.2%}）")
    print(f"{'类别':<14s}{'出现图片数':>10s}{'像素占比':>12s}")
    for name in VOC_SEG_CLASSES:
        share = pixel_counter[name] / max(total_pixels - ignore_pixels, 1)
        print(f"  {name:<12s}{image_counter[name]:>10d}{share:>11.2%}")
    print("-" * 66)
    print(f"[ok] 数据集描述文件: {data_yaml}")
    print(f"[next] python train.py --data {data_yaml.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
