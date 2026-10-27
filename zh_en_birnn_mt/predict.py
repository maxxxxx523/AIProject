from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from model import BiGRUEncoder, GRUDecoder, Seq2Seq
from prepare_data import tokenize


def load_model(path: Path, device: torch.device):
    if not path.is_file():
        raise SystemExit(f"找不到 checkpoint：{path}")
    ckpt = torch.load(path, map_location=device)
    if not isinstance(ckpt, dict) or not {"model", "meta", "model_args"}.issubset(ckpt):
        raise SystemExit(f"checkpoint 格式无效：{path}")
    meta, cfg = ckpt["meta"], ckpt["model_args"]
    src_pad, tgt_pad = meta["src_vocab"]["stoi"]["<pad>"], meta["tgt_vocab"]["stoi"]["<pad>"]
    enc = BiGRUEncoder(len(meta["src_vocab"]["itos"]), cfg["embedding_dim"], cfg["hidden_dim"], cfg["num_layers"], cfg["dropout"], src_pad)
    dec = GRUDecoder(len(meta["tgt_vocab"]["itos"]), cfg["embedding_dim"], cfg["hidden_dim"], cfg["num_layers"], cfg["dropout"], tgt_pad)
    model = Seq2Seq(enc, dec, device, meta["tgt_vocab"]["stoi"]["<bos>"], meta["tgt_vocab"]["stoi"]["<eos>"]).to(device)
    model.load_state_dict(ckpt["model"]); model.eval()
    return model, meta


@torch.no_grad()
def translate(model, meta, text: str, device, max_len: int):
    if max_len < 0:
        raise ValueError("max_len 必须为非负数")
    stoi = meta["src_vocab"]["stoi"]; itos = meta["tgt_vocab"]["itos"]
    ids = [stoi.get(t, stoi["<unk>"]) for t in tokenize(text, meta["src_lang"])]
    if not ids:
        return ""
    src = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(1)
    lengths = torch.tensor([len(ids)], dtype=torch.long, device=device)
    out = model.greedy_decode(src, lengths, max_len)[:, 0].tolist()
    words = []
    for i in out:
        tok = itos[i]
        if tok == "<eos>": break
        if tok not in {"<bos>", "<pad>"}: words.append(tok)
    return "".join(words) if meta["tgt_lang"] == "zh" else " ".join(words)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True, type=Path); ap.add_argument("--text"); ap.add_argument("--input-file", type=Path); ap.add_argument("--output-file", type=Path); ap.add_argument("--max-len", type=int, default=100); ap.add_argument("--device", default="auto")
    args = ap.parse_args(); device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    if args.text is None and args.input_file is None: raise SystemExit("请提供 --text 或 --input-file")
    if args.text is not None and args.input_file is not None:
        raise SystemExit("--text 和 --input-file 只能二选一")
    if args.max_len < 0:
        raise SystemExit("max-len 不能为负数")
    if args.input_file is not None and not args.input_file.is_file():
        raise SystemExit(f"找不到输入文件：{args.input_file}")
    model, meta = load_model(args.checkpoint, device)
    lines = [args.text] if args.text is not None else args.input_file.read_text(encoding="utf-8").splitlines()
    results = [translate(model, meta, x, device, args.max_len) for x in lines]
    if args.output_file:
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        args.output_file.write_text("\n".join(results) + "\n", encoding="utf-8")
    else: print("\n".join(results))


if __name__ == "__main__": main()
