"""IWSLT preprocessing, train-only vocabularies and padded batches."""
import html
import io
import json
import re
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIALS = ['<pad>', '<unk>', '<bos>', '<eos>']


def training_lines(text):
    # Drop metadata without dropping empty sentences before alignment.
    # splitlines() also splits U+0085/U+2028 inside some TED sentences.
    lines = text.split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    return [html.unescape(line.strip()) for line in lines
            if not re.match(r'^\s*</?[A-Za-z][^>]*>', line)]


def xml_segments(text):
    root = ET.fromstring(text)
    result = {}
    for doc in root.iter('doc'):
        for seg in doc.iter('seg'):
            key = (doc.attrib['docid'], seg.attrib['id'])
            if key in result:
                raise ValueError(f'Duplicate XML segment: {key}')
            result[key] = ''.join(seg.itertext()).strip()
    return result


def read_archive(archive, src, tgt, test_set):
    """Read nested archives as data; never extract archive paths to disk."""
    pair = f'{src}-{tgt}'
    with tarfile.open(archive, 'r:gz') as outer:
        candidates = [m for m in outer.getmembers()
                      if m.isfile() and m.name.endswith(f'/{pair}.tgz')
                      and not Path(m.name).name.startswith('._')]
        if len(candidates) != 1:
            raise ValueError(f'Expected one {pair}.tgz; found {len(candidates)}')
        nested = outer.extractfile(candidates[0])
        payload = nested.read()
    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as inner:
        def read(name):
            member = inner.getmember(f'{pair}/{name}')
            if not member.isfile():
                raise ValueError(f'Not a regular file: {name}')
            return inner.extractfile(member).read().decode('utf-8-sig')

        sources = training_lines(read(f'train.tags.{pair}.{src}'))
        targets = training_lines(read(f'train.tags.{pair}.{tgt}'))
        if len(sources) != len(targets):
            raise ValueError('Training source/target sentence counts differ')
        splits = {'train': list(zip(sources, targets))}
        for split, subset in [('valid', 'dev2010'), ('test', test_set)]:
            left = xml_segments(read(f'IWSLT16.TED.{subset}.{pair}.{src}.xml'))
            right = xml_segments(read(f'IWSLT16.TED.{subset}.{pair}.{tgt}.xml'))
            if left.keys() != right.keys():
                raise ValueError(f'{split}: source/target XML segment IDs differ')
            splits[split] = [(left[key], right[key]) for key in left]
    return splits


class Tokenizer:
    def __init__(self, language):
        from sacremoses import MosesTokenizer, MosesDetokenizer
        self.tokenizer = MosesTokenizer(lang=language)
        self.detokenizer = MosesDetokenizer(lang=language)

    def encode(self, text):
        return self.tokenizer.tokenize(text, return_str=False, escape=False)

    def decode(self, tokens):
        return self.detokenizer.detokenize(tokens)


class Vocab:
    def __init__(self, tokens):
        if tokens[:4] != SPECIALS or len(set(tokens)) != len(tokens):
            raise ValueError('Invalid vocabulary')
        self.tokens = tokens
        self.ids = {token: i for i, token in enumerate(tokens)}

    @classmethod
    def build(cls, sentences, size, min_freq):
        counts = Counter(token for sentence in sentences for token in sentence)
        return cls(SPECIALS + [token for token, count in counts.most_common()
                              if count >= min_freq and token not in SPECIALS][:size - 4])

    def encode(self, tokens):
        return [BOS] + [self.ids.get(token, UNK) for token in tokens] + [EOS]

    def decode(self, ids):
        result = []
        for idx in ids:
            if idx == EOS:
                break
            if idx not in (PAD, BOS):
                result.append(self.tokens[idx])
        return result


def load_data(directory):
    directory = Path(directory)
    meta = json.loads((directory / 'meta.json').read_text(encoding='utf-8'))
    vocabs = [Vocab(json.loads((directory / f'{lang}_vocab.json').read_text(encoding='utf-8')))
              for lang in (meta['src_lang'], meta['tgt_lang'])]
    return meta, *vocabs


def load_split(directory, split):
    with (Path(directory) / f'{split}.jsonl').open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle]


def collate_batch(rows):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    src = [torch.tensor(row['src'], dtype=torch.long) for row in rows]
    tgt = [torch.tensor(row['tgt'], dtype=torch.long) for row in rows]
    return (pad_sequence(src, batch_first=True, padding_value=PAD),
            torch.tensor([len(x) for x in src]),
            pad_sequence(tgt, batch_first=True, padding_value=PAD))
