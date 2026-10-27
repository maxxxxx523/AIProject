from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import BiGRUEncoder, GRUDecoder, Seq2Seq
from prepare_data import tokenize


class TranslationDataset(Dataset):
    def __init__(self, path: Path, meta: dict, split: str):
        self.rows = [json.loads(line) for line in (path / f"{split}.jsonl").open(encoding="utf-8")]
        self.meta = meta

    def __len__(self): return len(self.rows)

    def __getitem__(self, i): return self.rows[i]


def make_collate(meta: dict):
    src_stoi, tgt_stoi = meta["src_vocab"]["stoi"], meta["tgt_vocab"]["stoi"]
    src_lang, tgt_lang = meta["src_lang"], meta["tgt_lang"]
    src_unk, tgt_unk = src_stoi["<unk>"], tgt_stoi["<unk>"]
    def collate(rows):
        if not rows:
            raise ValueError("batch 不能为空")
        srcs = [[src_stoi.get(t, src_unk) for t in tokenize(x["src"], src_lang)] for x in rows]
        tgts = [[tgt_stoi["<bos>"]] + [tgt_stoi.get(t, tgt_unk) for t in tokenize(x["tgt"], tgt_lang)] + [tgt_stoi["<eos>"]] for x in rows]
        if any(not x for x in srcs):
            raise ValueError("源句不能为空；请先清洗数据或过滤空输入")
        src_lens = torch.tensor([len(x) for x in srcs], dtype=torch.long)
        max_src, max_tgt = max(map(len, srcs)), max(map(len, tgts))
        src = torch.full((max_src, len(rows)), src_stoi["<pad>"], dtype=torch.long)
        tgt = torch.full((max_tgt, len(rows)), tgt_stoi["<pad>"], dtype=torch.long)
        for i, (s, t) in enumerate(zip(srcs, tgts)):
            src[:len(s), i] = torch.tensor(s)
            tgt[:len(t), i] = torch.tensor(t)
        return src, src_lens, tgt
    return collate


def run_epoch(model, loader, optimizer, criterion, device, train: bool, clip: float):
    model.train(train)
    total_loss, total_tokens = 0.0, 0
    for src, lengths, trg in tqdm(loader, leave=False):
        src, lengths, trg = src.to(device), lengths.to(device), trg.to(device)
        if train: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            output = model(src, lengths, trg, 0.5 if train else 0.0)
            loss = criterion(output[1:].reshape(-1, output.size(-1)), trg[1:].reshape(-1))
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
        tokens = int((trg[1:] != criterion.ignore_index).sum().item())
        total_loss += loss.item() * tokens
        total_tokens += tokens
    return total_loss / max(total_tokens, 1)


def main():
    ap = argparse.ArgumentParser(description="训练 BiGRU seq2seq 模型（所有参数都有默认值）。")
    ap.add_argument("--data-dir", type=Path, default=Path("data/opus100_zh_en"),
                    help="数据目录，需包含 vocab.json 和 train/valid JSONL（默认 data/opus100_zh_en）")
    ap.add_argument("--save-dir", type=Path,
                    help="checkpoint 目录（默认 checkpoints/<源语言>_<目标语言>）")
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--embedding-dim", type=int, default=256); ap.add_argument("--hidden-dim", type=int, default=512)
    ap.add_argument("--num-layers", type=int, default=2); ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--device", default="auto"); ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(); random.seed(args.seed); torch.manual_seed(args.seed)
    if args.epochs < 1:
        raise SystemExit("epochs 至少为 1")
    if args.batch_size < 1:
        raise SystemExit("batch-size 至少为 1")
    if args.embedding_dim < 1 or args.hidden_dim < 1 or args.num_layers < 1:
        raise SystemExit("embedding-dim、hidden-dim 和 num-layers 必须为正数")
    if not 0 <= args.dropout < 1:
        raise SystemExit("dropout 必须在 [0, 1) 范围内")
    if args.lr <= 0 or args.clip <= 0:
        raise SystemExit("lr 和 clip 必须为正数")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    vocab_path = args.data_dir / "vocab.json"
    if not vocab_path.is_file():
        raise SystemExit(f"找不到 {vocab_path}；请先运行 python prepare_data.py，或用 --data-dir 指定数据目录")
    meta = json.loads(vocab_path.read_text(encoding="utf-8"))
    if args.save_dir is None:
        args.save_dir = Path("checkpoints") / f"{meta['src_lang']}_{meta['tgt_lang']}"
    args.save_dir.mkdir(parents=True, exist_ok=True)
    print(f"data_dir={args.data_dir} save_dir={args.save_dir} device={device}")
    collate = make_collate(meta)
    train_loader = DataLoader(TranslationDataset(args.data_dir, meta, "train"), args.batch_size, shuffle=True, collate_fn=collate)
    valid_loader = DataLoader(TranslationDataset(args.data_dir, meta, "valid"), args.batch_size, shuffle=False, collate_fn=collate)
    src_pad, tgt_pad = meta["src_vocab"]["stoi"]["<pad>"], meta["tgt_vocab"]["stoi"]["<pad>"]
    enc = BiGRUEncoder(len(meta["src_vocab"]["itos"]), args.embedding_dim, args.hidden_dim, args.num_layers, args.dropout, src_pad)
    dec = GRUDecoder(len(meta["tgt_vocab"]["itos"]), args.embedding_dim, args.hidden_dim, args.num_layers, args.dropout, tgt_pad)
    model = Seq2Seq(enc, dec, device, meta["tgt_vocab"]["stoi"]["<bos>"], meta["tgt_vocab"]["stoi"]["<eos>"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_pad)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        tr, va = run_epoch(model, train_loader, optimizer, criterion, device, True, args.clip), run_epoch(model, valid_loader, optimizer, criterion, device, False, args.clip)
        print(f"epoch {epoch:02d} train_loss={tr:.4f} train_ppl={math.exp(min(tr, 20)):.2f} valid_loss={va:.4f} valid_ppl={math.exp(min(va, 20)):.2f}")
        if va < best:
            best = va
            model_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            torch.save({"model": model.state_dict(), "meta": meta, "model_args": model_args}, args.save_dir / "best.pt")
            print(f"saved {args.save_dir / 'best.pt'}")


if __name__ == "__main__": main()
