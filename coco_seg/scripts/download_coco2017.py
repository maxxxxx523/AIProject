#!/usr/bin/env python
"""下载并解压 COCO 2017 数据集（图片 + 实例标注），用于目标检测训练。

用法::

    python scripts/download_coco2017.py --dest datasets/coco            # 全部
    python scripts/download_coco2017.py --dest datasets/coco --parts val annotations
    python scripts/download_coco2017.py --dest datasets/coco --keep-zip  # 保留压缩包

下载内容（官方地址）：
    train2017.zip              约 18 GB   118,287 张训练图
    val2017.zip                约  1 GB     5,000 张验证图
    annotations_trainval2017.zip 约 0.25 GB  instances_*.json / captions / person_keypoints

解压后目录::

    <dest>/images/train2017/*.jpg
    <dest>/images/val2017/*.jpg
    <dest>/annotations/instances_train2017.json
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cocodet.utils import get_logger  # noqa: E402

logger = get_logger("download")

URLS: dict[str, tuple[str, str]] = {
    # part: (url, 解压到的子目录，"." 表示 dest 本身)
    "train": ("https://images.cocodataset.org/zips/train2017.zip", "images"),
    "val": ("https://images.cocodataset.org/zips/val2017.zip", "images"),
    "annotations": (
        "https://images.cocodataset.org/annotations/annotations_trainval2017.zip",
        ".",
    ),
}

# 每个 part 解压后应出现的目录，用于判断是否已经下载过
EXPECTED: dict[str, tuple[str, ...]] = {
    "train": ("images/train2017",),
    "val": ("images/val2017",),
    "annotations": ("annotations",),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="下载 COCO2017 数据集（图片 + 实例标注）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dest", default="datasets/coco", help="COCO 根目录")
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["train", "val", "annotations"],
        choices=sorted(URLS),
        help="要下载的部分",
    )
    parser.add_argument("--zip-dir", default=None, help="压缩包缓存目录，默认 <dest>/_zips")
    parser.add_argument("--keep-zip", action="store_true", help="解压后保留 zip")
    parser.add_argument("--force", action="store_true", help="重新下载 / 重新解压")
    return parser.parse_args(argv)


def download(url: str, dst: Path, force: bool = False) -> Path:
    """下载 ``url`` 到 ``dst``，带进度条与断点临时文件。"""
    if dst.is_file() and dst.stat().st_size > 0 and not force:
        logger.info("已存在，跳过下载: %s (%.2f GB)", dst, dst.stat().st_size / 1e9)
        return dst

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    logger.info("下载 %s -> %s", url, dst)
    with urlopen(url, timeout=120) as response, tmp.open("wb") as f:
        total = int(response.headers.get("Content-Length") or 0)
        with tqdm(
            total=total or None,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dst.name,
        ) as bar:
            while True:
                chunk = response.read(8 << 20)  # 8 MB
                if not chunk:
                    break
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dst)
    return dst


def extract(zip_path: Path, dest: Path) -> None:
    """解压 zip 到 ``dest``（逐文件显示进度）。"""
    dest.mkdir(parents=True, exist_ok=True)
    logger.info("解压 %s -> %s", zip_path.name, dest)
    with zipfile.ZipFile(zip_path) as zf:
        for member in tqdm(zf.infolist(), desc=f"extract {zip_path.name}", unit="file"):
            zf.extract(member, dest)


def is_ready(dest: Path, part: str) -> bool:
    """该 part 是否已经下载并解压完成（目录存在且非空）。"""
    for path in expected_paths(dest, part):
        if not path.exists():
            return False
        if path.is_dir() and not any(path.iterdir()):
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dest = Path(args.dest).expanduser().resolve()
    zip_dir = Path(args.zip_dir).expanduser().resolve() if args.zip_dir else dest / "_zips"
    dest.mkdir(parents=True, exist_ok=True)

    for part in args.parts:
        url, sub = URLS[part]
        if is_ready(dest, part) and not args.force:
            logger.info("[%s] 已就绪，跳过: %s", part, expected_paths(dest, part)[0])
            continue

        zip_path = zip_dir / url.rsplit("/", 1)[-1]
        download(url, zip_path, force=args.force)
        extract(zip_path, dest if sub == "." else dest / sub)
        if not args.keep_zip:
            zip_path.unlink(missing_ok=True)

    logger.info("完成。数据集根目录: %s", dest)
    for part in args.parts:
        for path in expected_paths(dest, part):
            logger.info("  %-40s %s", path, "OK" if path.exists() else "缺失")
    logger.info("下一步: python scripts/prepare_dataset.py --coco-root %s", dest)
    return 0


def expected_paths(dest: Path, part: str) -> tuple[Path, ...]:
    """该 part 下载解压后应有的路径。"""
    return tuple(dest / rel for rel in EXPECTED[part])


if __name__ == "__main__":
    raise SystemExit(main())
