"""Prepare IWSLT16 from the user's local 2016-01.tgz."""
import argparse
import json
from pathlib import Path
from data import Tokenizer, Vocab, read_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', default='2016-01.tgz')
    parser.add_argument('--output', default='data/en-de')
    parser.add_argument('--src-lang', default='en')
    parser.add_argument('--tgt-lang', default='de')
    parser.add_argument('--test-set', default='tst2014')
    parser.add_argument('--vocab-size', type=int, default=30000)
    parser.add_argument('--min-freq', type=int, default=2)
    parser.add_argument('--max-length', type=int, default=80,
                        help='Maximum training tokens per sentence, excluding BOS/EOS')
    args = parser.parse_args()
    if args.src_lang == args.tgt_lang or args.vocab_size < 4 or args.min_freq < 1 or args.max_length < 1:
        parser.error('Check language pair, vocabulary size, frequency and maximum length')
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error('Output directory is not empty; choose a new directory')
    splits = read_archive(args.archive, args.src_lang, args.tgt_lang, args.test_set)
    src_tok, tgt_tok = Tokenizer(args.src_lang), Tokenizer(args.tgt_lang)
    tokenized = {}
    for split, rows in splits.items():
        kept = []
        for source, target in rows:
            source_tokens, target_tokens = src_tok.encode(source), tgt_tok.encode(target)
            if not source_tokens or not target_tokens:
                continue
            # Preserve full evaluation sets, including long sentences.
            if split == 'train' and max(len(source_tokens), len(target_tokens)) > args.max_length:
                continue
            kept.append((source_tokens, target_tokens, source, target))
        if not kept:
            raise ValueError(f'Empty {split} split')
        tokenized[split] = kept
        print(f'{split}: {len(rows)} -> {len(kept)} sentence pairs')
    src_vocab = Vocab.build((row[0] for row in tokenized['train']), args.vocab_size, args.min_freq)
    tgt_vocab = Vocab.build((row[1] for row in tokenized['train']), args.vocab_size, args.min_freq)
    output.mkdir(parents=True, exist_ok=True)
    for language, vocab in [(args.src_lang, src_vocab), (args.tgt_lang, tgt_vocab)]:
        (output / f'{language}_vocab.json').write_text(json.dumps(vocab.tokens, ensure_ascii=False), encoding='utf-8')
    for split, rows in tokenized.items():
        with (output / f'{split}.jsonl').open('w', encoding='utf-8') as handle:
            for source, target, source_text, target_text in rows:
                handle.write(json.dumps({'src': src_vocab.encode(source), 'tgt': tgt_vocab.encode(target),
                                         'source': source_text, 'target': target_text}, ensure_ascii=False) + '\n')
    meta = vars(args) | {'counts': {split: len(rows) for split, rows in tokenized.items()},
                         'tokenizer': 'sacremoses', 'valid_set': 'dev2010'}
    (output / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Prepared data: {output.resolve()}')


if __name__ == '__main__':
    main()
