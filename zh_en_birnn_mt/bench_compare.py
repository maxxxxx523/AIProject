"""对比实验：定位 train.py 慢的主因，并量化修复收益。

A 现状（每步 outputs 大张量 + 按 batch 随机取句）
B 按长度分桶（bucket batching）
C 分桶 + 逐步算 loss（不存 (T,B,V) 大张量、不做 DtoD 拷贝）
D C + batch 128 + cudnn.benchmark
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
from prepare_data import tokenize
from train import make_collate


def get_rows(path: Path, n: int):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in islice(f, n)]


def make_model(meta, device):
    src_pad = meta["src_vocab"]["stoi"]["<pad>"]
    tgt_pad = meta["tgt_vocab"]["stoi"]["<pad>"]
    enc = BiGRUEncoder(len(meta["src_vocab"]["itos"]), 256, 512, 2, 0.2, src_pad)
    dec = GRUDecoder(len(meta["tgt_vocab"]["itos"]), 256, 512, 2, 0.2, tgt_pad)
    m = Seq2Seq(enc, dec, device, meta["tgt_vocab"]["stoi"]["<bos>"], meta["tgt_vocab"]["stoi"]["<eos>"]).to(device)
    return m, nn.CrossEntropyLoss(ignore_index=tgt_pad), tgt_pad


def step_big(model, opt, crit, batch, device):
    """现状写法：forward 返回 (T,B,V)，再整块算 loss。"""
    src, lengths, trg = batch
    src, lengths, trg = src.to(device), lengths.to(device), trg.to(device)
    opt.zero_grad(set_to_none=True)
    out = model(src, lengths, trg, 0.5)
    loss = crit(out[1:].reshape(-1, out.size(-1)), trg[1:].reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item()


def step_stream(model, opt, crit, batch, device):
    """逐步算 loss，不分配 (T,B,V) 张量。"""
    src, lengths, trg = batch
    src, lengths, trg = src.to(device), lengths.to(device), trg.to(device)
    opt.zero_grad(set_to_none=True)
    _, hidden = model.encoder(src, lengths)
    token = trg[0]
    total, ntok = 0.0, 0
    for t in range(1, trg.size(0)):
        out, hidden = model.decoder(token, hidden)
        total = total + crit(out, trg[t])
        ntok += 1
        token = trg[t] if random.random() < 0.5 else out.argmax(1)
    loss = total / ntok
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item()


def bucketed_batches(rows, src_lens, bs, pool_factor=50, shuffle=True, seed=0):
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    if shuffle:
        rng.shuffle(idx)
    pool = bs * pool_factor
    for i in range(0, len(idx), pool):
        chunk = idx[i:i + pool]
        chunk.sort(key=lambda j: src_lens[j])
        for k in range(0, len(chunk), bs):
            yield chunk[k:k + bs]


def timed(name, model, opt, crit, batches, fn, device):
    if len(batches) < 4:
        raise ValueError("至少需要 4 个 batch（3 个预热 + 1 个测量）")
    for b in batches[:3]:
        fn(model, opt, crit, b, device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times, tlens, tgt_tok = [], [], 0
    for b in batches:
        tlens.append(int(b[2].size(0)))
        tgt_tok += int((b[2] != crit.ignore_index).sum())
        torch.cuda.synchronize(); t = time.perf_counter()
        fn(model, opt, crit, b, device)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
    per = statistics.median(times)
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"{name:28s} median {per*1000:6.0f} ms/batch  T_avg={statistics.mean(tlens):5.1f}  "
          f"peak={peak:4.1f} GiB  推算 {916090/(batches[0][0].size(1))*per/60:5.0f} min/epoch")
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/opus100_zh_en"))
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.pairs < 1 or args.batches < 1:
        raise SystemExit("pairs 和 batches 必须为正数")

    meta = json.loads((args.data_dir / "vocab.json").read_text(encoding="utf-8"))
    rows = get_rows(args.data_dir / "train.jsonl", args.pairs)
    collate = make_collate(meta)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    if device.type != "cuda":
        raise SystemExit("bench_compare 需要 CUDA；请使用带 CUDA 的 PyTorch 环境")
    src_lens = [len(tokenize(r["src"], meta["src_lang"])) for r in rows]

    bs = 64
    loader = DataLoader(rows, bs, shuffle=True, collate_fn=collate)
    rand_batches = [b for _, b in zip(range(args.batches + 3), loader)]

    bucketed = [collate([rows[j] for j in ids])
                for ids in bucketed_batches(rows, src_lens, bs)][: args.batches + 3]

    model, crit, _ = make_model(meta, device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)

    timed("A 现状 (big tensor)", model, opt, crit, rand_batches, step_big, device)
    timed("B 长度分桶 (big tensor)", model, opt, crit, bucketed, step_big, device)
    timed("C 分桶 + 逐步 loss", model, opt, crit, bucketed, step_stream, device)

    del model, opt
    torch.cuda.empty_cache()
    model2, crit2, _ = make_model(meta, device)
    opt2 = torch.optim.Adam(model2.parameters(), lr=3e-4)
    torch.backends.cudnn.benchmark = True
    bs2 = 128
    bucketed2 = [collate([rows[j] for j in ids])
                 for ids in bucketed_batches(rows, src_lens, bs2)][: args.batches + 3]
    timed("D C+batch128+benchmark", model2, opt2, crit2, bucketed2, step_stream, device)


if __name__ == "__main__":
    main()
