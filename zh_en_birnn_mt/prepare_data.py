"""从本地 ``opus-en-zh.zip`` 一键准备训练数据，无需联网。

默认运行：

    python prepare_data.py

会读取压缩包内 OPUS-100 ``en-zh`` 的 train / validation / test 三个 Parquet
分片，清洗（去空句、缺字段、超长句、重复句）后输出到 ``data/opus100_zh_en/``：

    train.jsonl  valid.jsonl  test.jsonl  vocab.json

其中 validation 分片写入 ``valid.jsonl``；词表只统计 train 分片。输出格式与
``train.py`` / ``predict.py`` 完全兼容（两者都会从本模块导入 ``tokenize``）。

常用变体：

    python prepare_data.py --max-pairs 50000        # 只取 5 万训练句对做快速实验
    python prepare_data.py --src-lang en --tgt-lang zh   # 反方向，输出到 data/opus100_en_zh
    python prepare_data.py --archive D:/data/opus-en-zh.zip --output-dir data/my_data
"""
from __future__ import annotations

import argparse
import io
import json
import re
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
EN_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
DEFAULT_ARCHIVE = Path(__file__).with_name("opus-en-zh.zip")
SPLIT_ALIASES = {
    "test": ("test",),
    "valid": ("validation", "valid", "dev"),
    "train": ("train",),
}
PROGRESS_EVERY = 100_000
BATCH_SIZE = 50_000


def tokenize(text: str, lang: str) -> list[str]:
    """字符级中文、词级英文；train.py / predict.py 依赖此函数，请勿改签名。"""
    text = " ".join(text.strip().split())
    if lang == "zh":
        return list(text.replace(" ", ""))
    return EN_TOKEN_RE.findall(text.lower())


def find_members(names: Iterable[str]) -> dict[str, list[str]]:
    """按文件名前缀找出各 split 的 parquet 分片（支持多分片）。"""
    names = list(names)
    members: dict[str, list[str]] = {}
    for split, prefixes in SPLIT_ALIASES.items():
        found = sorted(
            name
            for name in names
            if name.lower().endswith(".parquet")
            and any(Path(name).name.lower().startswith(prefix) for prefix in prefixes)
        )
        if not found:
            raise SystemExit(f"压缩包里找不到 {split} 的 parquet 分片")
        members[split] = found
    return members


def iter_pairs(zf: zipfile.ZipFile, names: Iterable[str]) -> Iterator[dict]:
    """从压缩包直接按批读取 parquet（读入内存，避免解压到磁盘），返回 translation 字典。"""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("缺少 pyarrow，请先运行：python -m pip install -r requirements.txt") from exc

    for name in names:
        with zf.open(name) as f:
            data = f.read()
        parquet = pq.ParquetFile(io.BytesIO(data))
        columns = parquet.schema_arrow.names
        if "translation" in columns:
            read_columns = ["translation"]
        elif "en" in columns and "zh" in columns:
            read_columns = ["en", "zh"]
        else:
            raise SystemExit(f"{name} 中找不到 translation 或 en/zh 列：{columns}")
        for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=read_columns):
            for row in batch.to_pylist():
                if "translation" in row:
                    yield row["translation"] or {}
                else:
                    yield {"en": row.get("en"), "zh": row.get("zh")}


def build_vocab(counts: Counter, min_freq: int, max_size: int | None) -> dict:
    words = [w for w, c in counts.most_common() if c >= min_freq and w not in SPECIALS]
    if max_size:
        words = words[: max(0, max_size - len(SPECIALS))]
    itos = SPECIALS + words
    return {"itos": itos, "stoi": {w: i for i, w in enumerate(itos)}}


def process_split(
    split: str,
    zf: zipfile.ZipFile,
    names: list[str],
    out_path: Path,
    args: argparse.Namespace,
    seen: set[tuple[str, str]],
    collect_vocab: bool,
    limit: int,
) -> tuple[int, Counter, Counter, Counter]:
    """清洗并写出一个 split；seen 用于跨 split 去重（避免验证/测试集泄漏到训练集）。"""
    stats: Counter = Counter()
    src_counts: Counter = Counter()
    tgt_counts: Counter = Counter()
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for pair in iter_pairs(zf, names):
            if limit and written >= limit:
                break
            stats["raw"] += 1
            src, tgt = pair.get(args.src_lang), pair.get(args.tgt_lang)
            if src is None or tgt is None:
                stats["missing"] += 1
                continue
            src, tgt = str(src).strip(), str(tgt).strip()
            src_tokens, tgt_tokens = tokenize(src, args.src_lang), tokenize(tgt, args.tgt_lang)
            # Keep the complete pair as the deduplication key.  Using the
            # process-randomized integer hash can silently drop different
            # sentence pairs when two hashes collide.
            key = (src, tgt)
            if not src_tokens or not tgt_tokens:
                stats["empty"] += 1
            elif len(src_tokens) > args.max_tokens or len(tgt_tokens) > args.max_tokens:
                stats["too_long"] += 1
            elif key in seen:
                stats["duplicate"] += 1
            else:
                seen.add(key)
                f.write(json.dumps({"src": src, "tgt": tgt}, ensure_ascii=False) + "\n")
                written += 1
                if collect_vocab:
                    src_counts.update(src_tokens)
                    tgt_counts.update(tgt_tokens)
            if stats["raw"] % PROGRESS_EVERY == 0:
                print(f"  {split}: 已读取 {stats['raw']} 行，保留 {written} 对", flush=True)
    return written, stats, src_counts, tgt_counts


def describe(split: str, stats: Counter, written: int) -> str:
    return (
        f"{split}: 读取 {stats['raw']} 行，保留 {written} 对"
        f"（空句 {stats['empty']}，超长 {stats['too_long']}，"
        f"重复 {stats['duplicate']}，缺字段 {stats['missing']}）"
    )


def main() -> None:
    started = time.perf_counter()
    ap = argparse.ArgumentParser(description="从本地 opus-en-zh.zip 准备 OPUS-100 训练数据（默认 zh -> en）。")
    ap.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE, help="数据集压缩包路径（默认脚本同目录的 opus-en-zh.zip）")
    ap.add_argument("--output-dir", type=Path, help="输出目录；默认 data/opus100_<源>_<目标>")
    ap.add_argument("--src-lang", choices=["zh", "en"], default="zh", help="源语言（默认 zh）")
    ap.add_argument("--tgt-lang", choices=["zh", "en"], default="en", help="目标语言（默认 en）")
    ap.add_argument("--max-pairs", type=int, default=0, help="train 最多保留多少对，0 表示全部（默认 0）")
    ap.add_argument("--max-tokens", type=int, default=100, help="单侧超过该 token 数的句对丢弃（默认 100）")
    ap.add_argument("--min-freq", type=int, default=1, help="词表最小词频（默认 1）")
    ap.add_argument("--max-vocab-size", type=int, default=50000, help="词表最大条目数，0 表示不限制（默认 50000）")
    args = ap.parse_args()

    if args.src_lang == args.tgt_lang:
        raise SystemExit("src-lang 和 tgt-lang 必须不同")
    if args.max_pairs < 0:
        raise SystemExit("max-pairs 不能为负数")
    if args.max_tokens < 1:
        raise SystemExit("max-tokens 至少为 1")
    if args.min_freq < 1:
        raise SystemExit("min-freq 至少为 1")
    if args.max_vocab_size < 0:
        raise SystemExit("max-vocab-size 不能为负数")

    archive = args.archive
    if not archive.is_file():
        raise SystemExit(f"找不到压缩包：{archive}；请确认文件位置，或用 --archive 指定")
    output_dir = args.output_dir or Path("data") / f"opus100_{args.src_lang}_{args.tgt_lang}"

    try:
        zf = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as exc:
        raise SystemExit(f"无法读取压缩包 {archive}：{exc}") from exc

    with zf:
        members = find_members(zf.namelist())
        limit_text = "全部" if args.max_pairs == 0 else f"最多 {args.max_pairs} 对"
        print(f"压缩包：{archive}")
        print(f"分片：train {len(members['train'])} 个、validation {len(members['valid'])} 个、test {len(members['test'])} 个")
        print(f"方向：{args.src_lang} -> {args.tgt_lang}；train 保留：{limit_text}")
        print(f"输出：{output_dir}")

        output_dir.mkdir(parents=True, exist_ok=True)
        seen: set[tuple[str, str]] = set()
        results = {}
        for split in ("test", "valid", "train"):
            out_path = output_dir / f"{split}.jsonl"
            written, stats, src_counts, tgt_counts = process_split(
                split,
                zf,
                members[split],
                out_path,
                args,
                seen,
                collect_vocab=(split == "train"),
                limit=args.max_pairs if split == "train" else 0,
            )
            results[split] = (written, stats, src_counts, tgt_counts)
            print(describe(split, stats, written))

    if results["train"][0] < 10:
        raise SystemExit("train 有效句对不足 10 条，请检查压缩包或参数")

    _, _, src_counts, tgt_counts = results["train"]
    src_vocab = build_vocab(src_counts, args.min_freq, args.max_vocab_size)
    tgt_vocab = build_vocab(tgt_counts, args.min_freq, args.max_vocab_size)
    meta = {
        "src_lang": args.src_lang,
        "tgt_lang": args.tgt_lang,
        "src_vocab": src_vocab,
        "tgt_vocab": tgt_vocab,
        "dataset": "Helsinki-NLP/opus-100",
        "archive": archive.name,
        "max_pairs": args.max_pairs,
        "max_tokens": args.max_tokens,
    }
    with (output_dir / "vocab.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(
        f"完成：train {results['train'][0]} / valid {results['valid'][0]} / test {results['test'][0]} 对，"
        f"源词表 {len(src_vocab['itos'])}、目标词表 {len(tgt_vocab['itos'])}，"
        f"用时 {time.perf_counter() - started:.1f}s"
    )
    print(f"数据目录：{output_dir.resolve()}")


if __name__ == "__main__":
    main()
