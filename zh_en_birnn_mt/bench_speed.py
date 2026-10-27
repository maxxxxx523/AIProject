"""临时性能诊断：测量 train.py 默认配置下每个 batch 的时间构成。

运行：python bench_speed.py [--pairs 20000] [--batches 60]
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from itertools import islice
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from model import BiGRUEncoder, GRUDecoder, Seq2Seq
from train import make_collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/opus100_zh_en"))
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--batches", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.pairs < 1 or args.batches < 1 or args.batch_size < 1:
        raise SystemExit("pairs、batches 和 batch-size 必须为正数")

    meta = json.loads((args.data_dir / "vocab.json").read_text(encoding="utf-8"))
    with (args.data_dir / "train.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in islice(f, args.pairs)]
    print(f"pairs={len(rows)} batch={args.batch_size} "
          f"vocab src={len(meta['src_vocab']['itos'])} tgt={len(meta['tgt_vocab']['itos'])}")

    collate = make_collate(meta)
    loader = DataLoader(rows, args.batch_size, shuffle=True, collate_fn=collate)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    if device.type != "cuda":
        raise SystemExit("bench_speed 需要 CUDA；请使用带 CUDA 的 PyTorch 环境")

    # ---- 1. 纯数据管线（分词 + padding）成本 ----
    n = min(20, len(loader))
    t0 = time.perf_counter()
    padded_tgt = real_tgt = padded_src = real_src = 0
    max_tgt = 0
    for i, (src, src_lens, tgt) in enumerate(loader):
        if i >= n:
            break
        padded_src += src.numel(); real_src += int(src_lens.sum())
        padded_tgt += tgt.numel(); real_tgt += int((tgt != meta["tgt_vocab"]["stoi"]["<pad>"]).sum())
        max_tgt = max(max_tgt, int(tgt.size(0)))
    dt = time.perf_counter() - t0
    print(f"[data] {n} batches 用时 {dt:.2f}s -> {dt/n*1000:.1f} ms/batch")
    print(f"[data] src 有效/padding = {real_src:,}/{padded_src:,} ({real_src/padded_src:.0%}), "
          f"tgt 有效/padding = {real_tgt:,}/{padded_tgt:,} ({real_tgt/padded_tgt:.0%}), 最长 tgt={max_tgt}")

    # ---- 2. 单个训练 step 的耗时（与 train.py 完全一致的写法）----
    src_pad, tgt_pad = meta["src_vocab"]["stoi"]["<pad>"], meta["tgt_vocab"]["stoi"]["<pad>"]
    enc = BiGRUEncoder(len(meta["src_vocab"]["itos"]), 256, 512, 2, 0.2, src_pad).to(device)
    dec = GRUDecoder(len(meta["tgt_vocab"]["itos"]), 256, 512, 2, 0.2, tgt_pad).to(device)
    model = Seq2Seq(enc, dec, device, meta["tgt_vocab"]["stoi"]["<bos>"], meta["tgt_vocab"]["stoi"]["<eos>"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    crit = nn.CrossEntropyLoss(ignore_index=tgt_pad)

    def step(src, lengths, trg, train=True):
        src, lengths, trg = src.to(device), lengths.to(device), trg.to(device)
        if train:
            opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            out = model(src, lengths, trg, 0.5 if train else 0.0)
            loss = crit(out[1:].reshape(-1, out.size(-1)), trg[1:].reshape(-1))
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        return loss.item()

    torch.cuda.reset_peak_memory_stats()
    it = iter(loader)
    warmup = min(5, len(loader))
    if warmup == 0:
        raise SystemExit("没有可用 batch")
    for _ in range(warmup):  # warmup
        step(*next(it))
    torch.cuda.synchronize()

    times, tgt_lens = [], []
    for _ in range(min(args.batches, max(0, len(loader) - warmup))):
        try:
            src, lengths, trg = next(it)
        except StopIteration:
            break
        tgt_lens.append(int(trg.size(0)))
        torch.cuda.synchronize(); t = time.perf_counter()
        step(src, lengths, trg)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
    peak = torch.cuda.max_memory_allocated() / 2**30
    if not times:
        raise SystemExit("可测 batch 不足；请增大 --pairs 或减小 --batches")
    per = statistics.median(times)
    print(f"[step] median {per*1000:.0f} ms/batch  (min {min(times)*1000:.0f}, max {max(times)*1000:.0f})")
    print(f"[step] 平均 tgt 长度 {statistics.mean(tgt_lens):.1f}，峰值显存 {peak:.2f} GiB")
    print(f"[step] 按 916090 句 / batch {args.batch_size} 推算：{916090/args.batch_size*per/60:.0f} 分钟/epoch（不含验证）")

    # ---- 3. 用 profiler 拆解一次 step ----
    # Start a fresh iterator because the warmup/measurement loops may have
    # consumed the original one completely.
    src, lengths, trg = next(iter(loader))
    src, lengths, trg = src.to(device), lengths.to(device), trg.to(device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            out = model(src, lengths, trg, 0.5)
            loss = crit(out[1:].reshape(-1, out.size(-1)), trg[1:].reshape(-1))
            loss.backward()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12))


if __name__ == "__main__":
    main()
