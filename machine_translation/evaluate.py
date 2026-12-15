"""Evaluate LSTM or GRU translations with corpus SacreBLEU."""
import argparse
import json

import torch
from sacrebleu.metrics import BLEU

from data import load_data, load_split
from predict import Translator
from predict_gru import GRUTranslator


def load_translator(checkpoint, device):
    """Read the checkpoint once and build the translator matching its model type."""
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model_type = saved.get('model_type', 'lstm')
    if model_type == 'gru':
        return GRUTranslator(checkpoint, device, saved=saved), model_type
    if model_type == 'lstm':
        return Translator(checkpoint, device, saved=saved), model_type
    raise ValueError(f'Unknown model type in checkpoint: {model_type!r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/en-de/best.pt')
    parser.add_argument('--data', default='data/en-de')
    parser.add_argument('--split', choices=['valid', 'test'], default='test')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-length', type=int, default=100)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    translator, model_type = load_translator(args.checkpoint, args.device)
    meta, src_vocab, tgt_vocab = load_data(args.data)
    if (meta != translator.meta or src_vocab.tokens != translator.src_vocab.tokens
            or tgt_vocab.tokens != translator.tgt_vocab.tokens):
        parser.error('Evaluation data does not match the checkpoint')
    rows = load_split(args.data, args.split)
    if not rows:
        parser.error('Evaluation split is empty')
    predictions = translator.translate([row['source'] for row in rows], args.batch_size, args.max_length)
    metric = BLEU(tokenize='13a')
    score = metric.corpus_score(predictions, [[row['target'] for row in rows]])
    print(json.dumps({'split': args.split, 'sentences': len(rows), 'model_type': model_type,
                      'BLEU': score.score, 'signature': str(metric.get_signature()),
                      'max_length': args.max_length}, indent=2))


if __name__ == '__main__':
    main()
