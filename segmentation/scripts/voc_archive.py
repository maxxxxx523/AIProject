# -*- coding: utf-8 -*-
"""VOC2012 压缩包读取 / 解压工具。

支持 ``.tar`` / ``.tar.gz`` / ``.tgz`` / ``.tar.bz2`` / ``.tar.xz``（由 ``tarfile`` 的
``r:*`` 模式自动识别，无需关心是否 gzip）。

特点
----
* **按需解压**：默认只解压语义分割真正需要的部分——
  ``ImageSets/Segmentation/*.txt`` + ``SegmentationClass/*.png`` +
  训练/验证划分里出现的 ``JPEGImages/*.jpg``，跳过 ``Annotations``、
  ``SegmentationObject`` 等无关内容，比整包解压省一半以上磁盘与时间；
* **断点续解**：目标文件已存在时自动跳过（``force=True`` 可强制覆盖）；
* **路径安全**：拒绝绝对路径与 ``..`` 穿越的成员；
* **自动定位**：压缩包内前缀（``VOCdevkit/VOC2012/``）自动探测，
  解压后返回真实的 VOC2012 根目录。

典型用法
--------
::

    from voc_archive import ensure_voc2012

    voc_root = ensure_voc2012("VOC2012.tar.gz")        # 解压到 datasets/ 并返回 VOC2012 根目录
    voc_root = ensure_voc2012()                        # 自动在项目根目录/datasets 下查找压缩包或已解压目录
"""

from __future__ import annotations

import shutil
import tarfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: 支持的压缩包后缀
ARCHIVE_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")

#: 判断压缩包内部结构用的路径片段（同时也是检测前缀的锚点）
_SEG_DIR = "ImageSets/Segmentation/"
_CLASS_DIR = "SegmentationClass/"
_IMAGE_DIR = "JPEGImages/"


def is_archive(path: str | Path) -> bool:
    """判断是否为受支持的压缩包文件。"""
    p = Path(path)
    return p.is_file() and p.name.lower().endswith(ARCHIVE_SUFFIXES)


def _safe_rel(name: str) -> str | None:
    """规范化压缩包成员路径；拒绝绝对路径与 ``..`` 穿越，非法返回 None。"""
    name = name.replace("\\", "/")
    if not name or name.startswith("/") or name.startswith("../"):
        return None
    if ".." in Path(name).parts:
        return None
    return name


def _scan(tar: tarfile.TarFile, splits: tuple[str, ...]) -> tuple[str, dict[str, list[str]]]:
    """一次遍历同时完成：探测内部前缀 + 读取划分文件内容（不解压到磁盘）。

    合并成单遍是为了尽量少解压压缩包——对 .tar.gz 而言每多遍历一遍就要多解压一次。
    """
    prefix = ""
    found: dict[str, list[str]] = {}
    for member in tar:
        if not member.isfile():
            continue
        name = _safe_rel(member.name)
        if not name:
            continue
        if not prefix:
            for key in (_SEG_DIR, _CLASS_DIR, _IMAGE_DIR):
                if key in name:
                    prefix = name[: name.index(key)]
                    break
        for split in splits:
            if split in found or not name.endswith(f"{_SEG_DIR}{split}.txt"):
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            text = fh.read().decode("utf-8", errors="ignore")
            found[split] = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return prefix, found


def find_voc_source(root: str | Path = PROJECT_ROOT) -> Path | None:
    """在 ``root`` 下自动查找已解压的 VOC2012 目录或压缩包。

    查找顺序：已解压的 ``datasets/VOCdevkit/VOC2012`` → ``VOCdevkit/VOC2012``
    → 根目录/``datasets`` 下名字含 ``VOC`` 的压缩包（或体积 > 500MB 的 tar 包）。
    """
    root = Path(root)
    for cand in (root / "datasets" / "VOCdevkit" / "VOC2012", root / "VOCdevkit" / "VOC2012"):
        if (cand / "SegmentationClass").is_dir():
            return cand

    best: tuple[int, Path] | None = None
    for d in (root, root / "datasets"):
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if not is_archive(p):
                continue
            size = p.stat().st_size
            named = "voc" in p.name.lower()
            if named or size > 500 * 1024**2:
                score = size + (10**12 if named else 0)
                if best is None or score > best[0]:
                    best = (score, p)
    return best[1] if best else None


def extract_voc2012(
    archive: str | Path,
    extract_root: str | Path | None = None,
    splits: tuple[str, ...] = ("train", "val"),
    full: bool = False,
    force: bool = False,
    verbose: bool = True,
) -> Path:
    """从压缩包中解压 VOC2012，并返回 VOC2012 根目录。

    Args:
        archive: 压缩包路径（``.tar`` / ``.tar.gz`` / ``.tgz`` / ``.tar.bz2`` / ``.tar.xz``）。
        extract_root: 解压目标目录，默认 ``<项目根>/datasets``。
        splits: 需要解压图片的划分（默认 train/val）。
        full: True 表示解压整包；False（默认）只解压分割所需文件。
        force: 是否覆盖已存在的文件。
        verbose: 是否打印进度。

    Returns:
        (Path): 解压后的 ``.../VOCdevkit/VOC2012`` 目录。
    """
    archive = Path(archive)
    if not archive.exists():
        raise FileNotFoundError(f"压缩包不存在: {archive}")
    if not is_archive(archive):
        raise ValueError(f"不支持的文件类型（需要 tar/tar.gz/tgz/tar.bz2/tar.xz）: {archive.name}")

    extract_root = Path(extract_root or (PROJECT_ROOT / "datasets")).resolve()
    extract_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- 第一遍：探测前缀 + 读取划分文件（只读少量文本，不解压到磁盘）----
    with tarfile.open(archive, "r:*") as tar:
        prefix, split_ids = _scan(tar, splits)
    if not prefix and not full:
        raise RuntimeError(f"压缩包内未找到 VOC 目录结构（SegmentationClass/、JPEGImages/）: {archive}")
    if not split_ids and not full:
        raise RuntimeError(
            f"压缩包内未找到 ImageSets/Segmentation 划分文件: {archive}\n（可加 --full-extract 直接解压整包）"
        )

    wanted: set[str] = set()
    for ids in split_ids.values():
        wanted.update(ids)
    if verbose:
        detail = "，".join(f"{k}={len(v)}" for k, v in split_ids.items()) or "未读取划分"
        print(f"[extract] 压缩包 : {archive}")
        print(f"[extract] 内部前缀: {prefix or '(根目录)'}")
        print(f"[extract] 划分    : {detail}")
        print(f"[extract] 目标目录: {extract_root}")
        print(f"[extract] 范围    : {'整包' if full else '仅语义分割所需文件'}")

    # ---- 第二遍：解压需要的成员 ----
    stats = {"written": 0, "skipped": 0, "bytes": 0}

    def want(rel: str) -> bool:
        if full:
            return True
        tail = rel[len(prefix):] if rel.startswith(prefix) else rel
        if tail.startswith(_SEG_DIR) or tail.startswith(_CLASS_DIR):
            return True
        if tail.startswith(_IMAGE_DIR):
            return Path(tail).stem in wanted
        return False

    with tarfile.open(archive, "r:*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            rel = _safe_rel(member.name)
            if rel is None or not want(rel):
                continue
            dst = extract_root / rel
            if dst.exists() and not force:
                stats["skipped"] += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is None:
                continue
            with open(dst, "wb") as fh:
                shutil.copyfileobj(src, fh, 1024 * 1024)
            stats["written"] += 1
            stats["bytes"] += member.size
            if verbose and stats["written"] % 500 == 0:
                print(f"  [extract] 已解压 {stats['written']} 个文件 "
                      f"({stats['bytes'] / 1024**2:.0f} MB, {time.time() - t0:.0f}s)")

    voc_root = extract_root / prefix if prefix else extract_root
    if not (voc_root / "SegmentationClass").is_dir():
        raise RuntimeError(f"解压完成但未找到 {voc_root / 'SegmentationClass'}，请检查压缩包内容")

    if verbose:
        print(
            f"[extract] 完成: 新解压 {stats['written']} 个，跳过已存在 {stats['skipped']} 个，"
            f"写入 {stats['bytes'] / 1024**2:.0f} MB，耗时 {time.time() - t0:.1f}s"
        )
        print(f"[extract] VOC2012 根目录: {voc_root}")
    return voc_root


def ensure_voc2012(
    source: str | Path | None = None,
    extract_root: str | Path | None = None,
    splits: tuple[str, ...] = ("train", "val"),
    full: bool = False,
    force: bool = False,
    verbose: bool = True,
) -> Path:
    """确保 VOC2012 可用：接受目录、压缩包，或自动查找。

    Args:
        source: ``None``/``"auto"`` 表示自动查找；可以是已解压的目录或压缩包路径。
        extract_root: 压缩包解压目标目录（默认 ``<项目根>/datasets``）。
        splits: 需要解压的划分。
        full: 压缩包是否整包解压。
        force: 是否覆盖已存在文件。
        verbose: 是否打印日志。

    Returns:
        (Path): VOC2012 根目录（含 ``JPEGImages`` / ``SegmentationClass`` / ``ImageSets``）。
    """
    if source is None or (isinstance(source, str) and source.strip().lower() in {"", "auto"}):
        found = find_voc_source()
        if found is None:
            raise FileNotFoundError(
                "未找到 VOC2012 数据：既没有已解压的 datasets/VOCdevkit/VOC2012，"
                "也没有找到 VOC*.tar / VOC*.tar.gz 压缩包。\n"
                "请将压缩包放到项目根目录（或 datasets/ 下），或用 --source 指定路径。"
            )
        source = found
        if verbose:
            print(f"[info] 自动定位到: {source}")

    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"数据源不存在: {p}（应为 VOC2012 目录或 .tar/.tar.gz 压缩包）")
    if p.is_dir():
        for cand in (p, p / "VOCdevkit" / "VOC2012", p / "VOC2012"):
            if (cand / "SegmentationClass").is_dir():
                return cand.resolve()
        raise FileNotFoundError(
            f"目录中没有 VOC2012 结构（需要 SegmentationClass/、JPEGImages/、ImageSets/）: {p}"
        )

    if is_archive(p):
        return extract_voc2012(p, extract_root=extract_root, splits=splits, full=full, force=force, verbose=verbose)

    raise ValueError(f"无法识别的数据源: {p}（应为 VOC2012 目录或 .tar/.tar.gz 压缩包）")


def main(argv: list[str] | None = None) -> int:
    """命令行入口：``python scripts/voc_archive.py VOC2012.tar.gz``。"""
    import argparse

    parser = argparse.ArgumentParser(
        description="读取/解压 VOC2012 压缩包（.tar/.tar.gz/.tgz/.tar.bz2/.tar.xz）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("source", nargs="?", default="auto", help="压缩包或已解压目录；auto=自动查找")
    parser.add_argument("--extract-dir", default=None, help="解压目标目录")
    parser.add_argument("--full", action="store_true", help="整包解压（默认只解压语义分割所需文件）")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的文件")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], help="需要解压图片的划分")
    args = parser.parse_args(argv)

    try:
        voc_root = ensure_voc2012(
            args.source,
            extract_root=args.extract_dir,
            splits=tuple(args.splits),
            full=args.full,
            force=args.force,
        )
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as err:
        print(f"[ERROR] {err}")
        return 1
    print(f"[ok] VOC2012 已就绪: {voc_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
