"""Train the LSTM or GRU translator on preprocessed IWSLT data."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from data import PAD, collate_batch, load_data, load_split
from gru_model import GRUSeq2Seq
from model import Seq2Seq

# A checkpoint records its family as `model_type`; prediction reads it back to
# load the matching class.  Both families share everything else in this file.
MODELS = {
    'lstm': {'class': Seq2Seq, 'output': 'checkpoints/en-de'},
    'gru': {'class': GRUSeq2Seq, 'output': 'checkpoints/en-de-gru'},
}
MODEL_CHOICES = {'1': 'lstm', '2': 'gru', 'lstm': 'lstm', 'gru': 'gru'}


def choose_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable. Install a CUDA-enabled PyTorch or use --device cpu')
    return device


def make_scaler(use_amp):
    if not use_amp:
        return None
    # torch.amp.GradScaler was introduced after the minimum supported PyTorch 2.2.
    return (torch.amp.GradScaler('cuda') if hasattr(torch.amp, 'GradScaler')
            else torch.cuda.amp.GradScaler())


def prompt_model():
    """Let the user pick a model family when --model was not supplied."""
    print('请选择要训练的模型：\n  1. LSTM（默认）\n  2. GRU', flush=True)
    while True:
        try:
            answer = input('输入 1 或 2: ').strip().lower()
        except EOFError:
            print('没有检测到交互输入，使用默认模型 LSTM；可用 --model 直接指定。', flush=True)
            return 'lstm'
        except KeyboardInterrupt:
            raise SystemExit('\n已取消训练。')
        if not answer:
            return 'lstm'
        if answer in MODEL_CHOICES:
            return MODEL_CHOICES[answer]
        print('无效输入：请输入 1（LSTM）或 2（GRU）。', flush=True)


def run_epoch(model, loader, criterion, device, optimizer=None, clip=1.0, log_every=100,
              scaler=None):
    training = optimizer is not None
    use_amp = device.type == 'cuda' and scaler is not None and scaler.is_enabled()
    model.train(training)
    total_loss, total_tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for batch, (source, lengths, target) in enumerate(loader, 1):
            source, target = source.to(device), target.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            labels = target[:, 1:]
            token_count = labels.ne(PAD).sum().item()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(source, lengths, target)
                loss_sum = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            if not torch.isfinite(loss_sum):
                raise RuntimeError('Non-finite loss; check the data and learning rate')
            if training:
                loss = loss_sum / token_count
                if use_amp:
                    scaler.scale(loss).backward()
                    # Clip real gradients, then let the scaler skip overflowed updates.
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=False)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
                    optimizer.step()
            total_loss += loss_sum.detach().item()
            total_tokens += token_count
            if training and log_every and batch % log_every == 0:
                print(f'  batch {batch}/{len(loader)} token_loss={total_loss / total_tokens:.4f}', flush=True)
    return total_loss / total_tokens


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=list(MODELS), default=None,
                        help='Skip the interactive menu; inferred from --resume when omitted')
    parser.add_argument('--data', default='data/en-de')
    parser.add_argument('--output',
                        help='Checkpoint directory; defaults to the model directory or the '
                             'directory holding the resumed checkpoint')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--embedding-dim', type=int, default=256)
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument('--num-layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--clip', type=float, default=1.0)
    parser.add_argument('--patience', type=int, default=5, help='0 disables early stopping')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--amp', action='store_true', help='Enable CUDA float16 mixed precision')
    parser.add_argument('--num-workers', type=int, default=0, help='0 is suitable for Windows')
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--resume', help='Path to last.pt; resume at the next epoch')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.embedding_dim, args.hidden_dim, args.num_layers) < 1:
        parser.error('Epoch count, batch size and model dimensions must be positive')
    if not 0 <= args.dropout < 1 or args.lr <= 0 or args.clip <= 0 or args.patience < 0 or args.num_workers < 0:
        parser.error('Invalid dropout, learning rate, gradient clip, patience or workers')
    if args.model is None and not args.resume:
        args.model = prompt_model()
        print(f'已选择 {args.model.upper()}。', flush=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = choose_device(args.device)
    use_amp = args.amp and device.type == 'cuda'
    scaler = make_scaler(use_amp)
    if args.amp and not use_amp:
        print('AMP requires CUDA; using float32 on CPU.', flush=True)
    meta, src_vocab, tgt_vocab = load_data(args.data)
    train_rows, valid_rows = load_split(args.data, 'train'), load_split(args.data, 'valid')
    if not train_rows or not valid_rows:
        parser.error('Training and validation splits must be nonempty')
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        saved_model = checkpoint.get('model_type', 'lstm')
        if saved_model not in MODELS:
            parser.error(f'Unknown model type in checkpoint: {saved_model!r}')
        if args.model is None:
            args.model = saved_model
        elif args.model != saved_model:
            parser.error(f'Checkpoint model type is {saved_model}; pass --model {saved_model}')
        if (checkpoint['src_vocab'] != src_vocab.tokens or checkpoint['tgt_vocab'] != tgt_vocab.tokens
                or checkpoint['meta'] != meta):
            parser.error('Resume data/vocabularies do not match the checkpoint')
        config = checkpoint['config']
    else:
        args.model = args.model or 'lstm'
        config = dict(src_vocab_size=len(src_vocab.tokens), tgt_vocab_size=len(tgt_vocab.tokens),
                      embedding_dim=args.embedding_dim, hidden_dim=args.hidden_dim,
                      num_layers=args.num_layers, dropout=args.dropout)
    model = MODELS[args.model]['class'](**config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_epoch, best_loss, bad_epochs = 1, float('inf'), 0
    if checkpoint:
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if scaler is not None and checkpoint.get('scaler'):
            scaler.load_state_dict(checkpoint['scaler'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss, bad_epochs = checkpoint['best_loss'], checkpoint['bad_epochs']
        random.setstate(checkpoint['python_rng'])
        torch.set_rng_state(checkpoint['torch_rng'])
        if device.type == 'cuda' and checkpoint.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    if start_epoch > args.epochs:
        parser.error('--epochs must exceed the number of completed epochs')
    if args.output:
        output = Path(args.output)
    elif args.resume:
        output = Path(args.resume).parent
    else:
        output = Path(MODELS[args.model]['output'])
    if not args.resume and output.exists() and any(output.iterdir()):
        parser.error('Output directory is not empty; use --resume or choose another output directory')
    output.mkdir(parents=True, exist_ok=True)
    train_loader = DataLoader(train_rows, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_batch, num_workers=args.num_workers)
    valid_loader = DataLoader(valid_rows, batch_size=args.batch_size, shuffle=False,
                              collate_fn=collate_batch, num_workers=args.num_workers)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, reduction='sum')
    print(f'Model: {args.model.upper()}; device: {device}; '
          f'parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)
    print(f'Precision: {"AMP float16" if use_amp else "float32"}', flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.monotonic()
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer, args.clip,
                               args.log_every, scaler=scaler)
        valid_loss = run_epoch(model, valid_loader, criterion, device, scaler=scaler)
        improved = valid_loss < best_loss
        if improved:
            best_loss, bad_epochs = valid_loss, 0
        else:
            bad_epochs += 1
        state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'config': config,
                 'model_type': args.model, 'meta': meta, 'src_vocab': src_vocab.tokens,
                 'tgt_vocab': tgt_vocab.tokens, 'epoch': epoch, 'best_loss': best_loss,
                 'bad_epochs': bad_epochs,
                 'scaler': scaler.state_dict() if scaler is not None else None,
                 'torch_rng': torch.get_rng_state(), 'python_rng': random.getstate(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}
        save_checkpoint(output / 'last.pt', state)
        if improved:
            save_checkpoint(output / 'best.pt', state)
        metrics = {'epoch': epoch, 'train_loss': train_loss, 'valid_loss': valid_loss,
                   'valid_ppl': math.exp(min(valid_loss, 50)), 'seconds': time.monotonic() - started}
        with (output / 'history.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(metrics) + '\n')
        print(json.dumps(metrics), flush=True)
        if args.patience and bad_epochs >= args.patience:
            print('Early stopping: validation loss stopped improving.')
            break
    print(f'Best validation loss: {best_loss:.4f}; checkpoints: {output.resolve()}')


if __name__ == '__main__':
    main()
