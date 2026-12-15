"""数据集目录布局管理。

训练/验证时期望的目录结构（``labels/`` 由 ``scripts/prepare_dataset.py`` 生成）::

    datasets/coco/
    ├── annotations/
    │   ├── instances_train2017.json
    │   └── instances_val2017.json
    ├── images/
    │   ├── train2017/            # 118,287 张 jpg
    │   └── val2017/              # 5,000 张 jpg
    └── labels/
        ├── train2017/            # 与图片同名的 .txt，每行 "cls cx cy w h"
        └── val2017/

Ultralytics 通过把图片路径中的 ``/images/`` 替换成 ``/labels/`` 来定位标签
（见 ``ultralytics.data.utils.img2label_paths``），所以图片必须位于名为 ``images``
的目录下。若 COCO 压缩包被解压成 ``datasets/coco/train2017/`` 这种扁平结构，
:func:`ensure_image_layout` 会自动创建目录联接（Windows junction / POSIX symlink）。
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

from .constants import NUM_CLASSES, COCO80_NAMES
from .utils import dump_yaml, get_logger, posix

logger = get_logger("cocodet.dataset")

# COCO2017 每个 split 对应的实例标注文件
ANN_FILES: dict[str, str] = {
    "train2017": "instances_train2017.json",
    "val2017": "instances_val2017.json",
}

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
LABEL_SUFFIXES = frozenset({".txt"})

LAYOUT_HINT = """
期望的目录结构：
  <coco_root>/images/train2017/*.jpg
  <coco_root>/images/val2017/*.jpg
  <coco_root>/annotations/instances_train2017.json
  <coco_root>/annotations/instances_val2017.json
可先运行: python scripts/download_coco2017.py --dest <coco_root>
""".strip()


# ---------------------------------------------------------------------------
# 路径解析
# ---------------------------------------------------------------------------
def resolve_root(root: str | Path) -> Path:
    """校验并返回 COCO 根目录（绝对路径）。"""
    path = Path(root).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"COCO 根目录不存在: {path}\n{LAYOUT_HINT}")
    return path.resolve()


def image_dir(root: str | Path, split: str) -> Path:
    """``<root>/images/<split>``"""
    return Path(root) / "images" / split


def label_dir(root: str | Path, split: str) -> Path:
    """``<root>/labels/<split>``"""
    return Path(root) / "labels" / split


def annotation_file(root: str | Path, split: str) -> Path:
    """``<root>/annotations/instances_<split>.json``"""
    if split not in ANN_FILES:
        raise KeyError(f"未知 split: {split}（可选: {sorted(ANN_FILES)}）")
    return Path(root) / "annotations" / ANN_FILES[split]


def list_files(directory: str | Path, suffixes: Iterable[str]) -> list[Path]:
    """列出目录下（不递归）指定后缀的文件，按名称排序。"""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    suffix_set = {s.lower() for s in suffixes}
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in suffix_set)


# ---------------------------------------------------------------------------
# 目录联接 / 软链接
# ---------------------------------------------------------------------------
def create_dir_link(link: str | Path, target: str | Path) -> None:
    """创建指向 ``target`` 的目录联接（Windows junction 或 POSIX 符号链接）。

    Windows 上使用 ``mklink /J``，不需要管理员权限，也不占额外磁盘空间。
    """
    link, target = Path(link), Path(target)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists():
        if link.is_dir() and not any(link.iterdir()):
            link.rmdir()  # 空目录直接删掉，避免 mklink 报"已存在"
        else:
            raise FileExistsError(f"链接目标已存在且非空: {link}")

    if os.name == "nt":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target.absolute())],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise OSError(
                f"创建目录联接失败: {link} -> {target}\n"
                f"{proc.stdout.strip()}\n{proc.stderr.strip()}"
            )
    else:
        link.symlink_to(target.absolute(), target_is_directory=True)


def ensure_image_layout(
    root: str | Path,
    splits: Sequence[str],
    link: bool = True,
) -> dict[str, Path]:
    """确保每个 split 的图片位于 ``<root>/images/<split>/``。

    若图片位于 ``<root>/<split>/``（官方压缩包直接解压的结果），
    在 ``link=True`` 时自动建目录联接；否则报错并给出提示。
    """
    root = Path(root)
    resolved: dict[str, Path] = {}
    for split in splits:
        target = image_dir(root, split)
        if target.is_dir() and any(target.iterdir()):
            resolved[split] = target
            continue

        legacy = root / split
        if legacy.is_dir() and any(legacy.iterdir()):
            if not link:
                raise FileNotFoundError(
                    f"{target} 不存在，而图片在 {legacy}。\n"
                    f"请加 --link 参数自动创建目录联接，或手动执行：\n"
                    f'  mklink /J "{target}" "{legacy}"'
                )
            create_dir_link(target, legacy)
            logger.info("已创建目录联接: %s -> %s", target, legacy)
            resolved[split] = target
            continue

        raise FileNotFoundError(
            f"找不到 {split} 的图片目录（尝试过 {target} 和 {legacy}）\n{LAYOUT_HINT}"
        )
    return resolved


# ---------------------------------------------------------------------------
# dataset YAML
# ---------------------------------------------------------------------------
def build_data_yaml(
    root: str | Path,
    out_path: str | Path,
    train_split: str = "train2017",
    val_split: str = "val2017",
) -> Path:
    """生成 Ultralytics 目标检测数据集 YAML（80 类）。"""
    names = {i: name for i, name in enumerate(COCO80_NAMES)}
    data = {
        "path": posix(root),
        "train": f"images/{train_split}",
        "val": f"images/{val_split}",
        "nc": NUM_CLASSES,
        "names": names,
    }
    header = (
        "# COCO2017 目标检测数据集配置（由 scripts/prepare_dataset.py 自动生成）\n"
        "# 标签格式: cls cx cy w h（全部归一化到 0~1），共 80 类\n"
    )
    return dump_yaml(data, out_path, header=header)


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------
def dataset_stats(root: str | Path, splits: Sequence[str]) -> dict[str, dict[str, int]]:
    """统计每个 split 的图片数、标签文件数、缺失标签数。"""
    stats: dict[str, dict[str, int]] = {}
    for split in splits:
        images = list_files(image_dir(root, split), IMAGE_SUFFIXES)
        labels = list_files(label_dir(root, split), LABEL_SUFFIXES)
        label_stems = {p.stem for p in labels}
        stats[split] = {
            "images": len(images),
            "labels": len(labels),
            "missing_labels": sum(1 for p in images if p.stem not in label_stems),
        }
    return stats


def format_stats(stats: dict[str, dict[str, int]]) -> str:
    """把 :func:`dataset_stats` 的结果格式化成可读文本。"""
    lines = [f"{'split':<12}{'images':>10}{'labels':>10}{'missing':>10}"]
    for split, item in stats.items():
        lines.append(
            f"{split:<12}{item['images']:>10,}{item['labels']:>10,}{item['missing_labels']:>10,}"
        )
    return "\n".join(lines)
