"""Translate text or UTF-8 files with a trained GRU checkpoint."""
import argparse
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from data import PAD, Tokenizer, Vocab
from gru_model import GRUSeq2Seq
from train import choose_device


class GRUTranslator:
    def __init__(self, checkpoint, device='auto', saved=None):
        self.device = choose_device(device)
        if saved is None:
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved.get('model_type') != 'gru':
            raise ValueError('Checkpoint was not trained with --model gru; use predict.py for LSTM checkpoints')
        self.meta = saved['meta']
        self.src_vocab, self.tgt_vocab = Vocab(saved['src_vocab']), Vocab(saved['tgt_vocab'])
        self.src_tokenizer = Tokenizer(self.meta['src_lang'])
        self.tgt_tokenizer = Tokenizer(self.meta['tgt_lang'])
        self.model = GRUSeq2Seq(**saved['config']).to(self.device)
        self.model.load_state_dict(saved['model'])
        self.model.eval()

    @torch.inference_mode()
    def translate(self, texts, batch_size=32, max_length=100):
        if batch_size < 1 or max_length < 1:
            raise ValueError('Batch size and maximum length must be positive')
        results = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset:offset + batch_size]
            # Preserve blank lines while avoiding meaningless BOS/EOS-only inference.
            nonempty = [i for i, text in enumerate(batch) if text.strip()]
            translated = [''] * len(batch)
            if nonempty:
                encoded = [torch.tensor(self.src_vocab.encode(self.src_tokenizer.encode(batch[i])),
                                        dtype=torch.long) for i in nonempty]
                lengths = torch.tensor([len(row) for row in encoded])
                source = pad_sequence(encoded, batch_first=True, padding_value=PAD).to(self.device)
                predictions = self.model.generate(source, lengths, max_length).cpu().tolist()
                for index, ids in zip(nonempty, predictions):
                    translated[index] = self.tgt_tokenizer.decode(self.tgt_vocab.decode(ids))
            results.extend(translated)
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/en-de-gru/best.pt')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--text', help='One source sentence')
    inputs.add_argument('--input', help='UTF-8 source file, one sentence per line')
    parser.add_argument('--output', help='Write UTF-8 translations to this file')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-length', type=int, default=100)
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    args = parser.parse_args()
    translator = GRUTranslator(args.checkpoint, args.device)
    texts = [args.text] if args.text is not None else Path(args.input).read_text(encoding='utf-8-sig').splitlines()
    translations = translator.translate(texts, args.batch_size, args.max_length)
    output = '\n'.join(translations) + ('\n' if translations else '')
    if args.output:
        Path(args.output).write_text(output, encoding='utf-8')
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
