"""Chat-style web UI for the translators behind predict.py and predict_gru.py.

The browser talks to this Flask app through Server-Sent Events.  Every decoding
step is streamed with the target token, its probability and the attention
weights over the source sentence, so the UI can show what the model is doing
while it translates instead of a plain spinner.

Both checkpoint families can be loaded at once: `/api/status` lists them and
every `/api/translate` request may pick one by id, so the page can switch
between LSTM and GRU without restarting the server.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import torch
from flask import Flask, Response, jsonify, render_template, request

from data import BOS, EOS, PAD, UNK
from predict import Translator
from predict_gru import GRUTranslator

MAX_TEXT_CHARS = 20_000
MAX_LINES = 50
DEFAULT_CHECKPOINTS = {
    'lstm': 'checkpoints/en-de/best.pt',
    'gru': 'checkpoints/en-de-gru/best.pt',
}
LANGUAGE_NAMES = {'en': '英语', 'de': '德语', 'fr': '法语', 'it': '意大利语', 'es': '西班牙语'}
FALLBACK_EXAMPLES = [
    'Thank you very much.',
    "So, we've always been trying to ask big questions.",
    'I look forward to talking with all of you.',
    'This is a completely unsustainable pattern.',
]


def sse(payload):
    """Encode one event for an EventSource-style stream."""
    return 'data: ' + json.dumps(payload, ensure_ascii=False) + '\n\n'


class ChatTranslator:
    """Wrap a translator and expose greedy decoding as a stream of events."""

    def __init__(self, translator, kind, max_length=100, lock=None):
        self.translator = translator
        self.kind = kind
        self.max_length = max_length
        self.model = translator.model
        self.model.eval()
        self.device = translator.device
        # The Flask development server handles requests in parallel; every
        # loaded model shares one lock so GPU inference cannot interleave.
        self.lock = lock or threading.Lock()

    def _attention(self, state, keys, mask):
        """Recompute the attention distribution that `step` is about to use."""
        hidden = state[-1] if self.kind == 'gru' else state[0][-1]
        query = self.model.query(hidden).unsqueeze(1)
        scores = self.model.energy(torch.tanh(keys + query)).squeeze(-1)
        return scores.masked_fill(~mask, float('-inf')).softmax(dim=1)[0]

    def _partial(self, ids):
        return self.translator.tgt_tokenizer.decode(self.translator.tgt_vocab.decode(ids))

    def stream(self, text, max_length=None):
        """Yield event dictionaries for one chat turn.

        Blank lines are preserved as empty translations, matching
        `Translator.translate` / `GRUTranslator.translate`.
        """
        max_length = self.max_length if max_length is None else max_length
        if not 1 <= max_length <= 500:
            raise ValueError('最大生成长度必须在 1 到 500 之间')
        lines = text.splitlines()
        pending = [(index, line.strip()) for index, line in enumerate(lines) if line.strip()]
        if not pending:
            raise ValueError('请输入要翻译的句子')
        if len(pending) > MAX_LINES:
            raise ValueError(f'一次最多翻译 {MAX_LINES} 行')

        started = time.perf_counter()
        translations = [''] * len(lines)
        with self.lock, torch.inference_mode():
            yield {
                'type': 'thinking',
                'lines': len(pending),
                'total_lines': len(lines),
                'device': str(self.device),
                'model': self.kind,
                'max_length': max_length,
            }
            for order, (line_index, line) in enumerate(pending, 1):
                tokens = self.translator.src_tokenizer.encode(line)
                ids = self.translator.src_vocab.encode(tokens)
                source = torch.tensor([ids], dtype=torch.long, device=self.device)
                lengths = torch.tensor([len(ids)])
                yield {
                    'type': 'line',
                    'line': line_index,
                    'order': order,
                    'total': len(pending),
                    'source': line,
                    'tokens': tokens,
                    'ids': ids[1:-1],
                    'unks': sum(1 for token in tokens if self.translator.src_vocab.ids.get(token, UNK) == UNK),
                }

                encoded, keys, mask, state = self.model.encode(source, lengths)
                token = torch.full((1,), BOS, dtype=torch.long, device=self.device)
                generated = []
                line_started = time.perf_counter()
                truncated = True
                for step in range(max_length):
                    # Same query as `model.step`, but kept for visualization.
                    weights = self._attention(state, keys, mask)
                    logits, state = self.model.step(token, state, encoded, keys, mask)
                    logits[:, [PAD, BOS]] = float('-inf')
                    probs = torch.softmax(logits, dim=-1)
                    token = probs.argmax(dim=-1)
                    chosen = int(token.item())
                    if chosen == EOS:
                        truncated = False
                        break
                    generated.append(chosen)
                    probability = float(probs[0, chosen].item())
                    rank = int((probs[0] > probs[0, chosen]).sum().item()) + 1
                    # Batch size is one, so keys cover exactly the source ids;
                    # drop the BOS/EOS slots and renormalize over real words so
                    # the UI percentages refer to the visible sentence.
                    attention = weights[1:1 + len(tokens)]
                    attention = (attention / attention.sum()).detach().float().cpu().tolist()
                    yield {
                        'type': 'token',
                        'line': line_index,
                        'step': len(generated),
                        'token': self.translator.tgt_vocab.tokens[chosen],
                        'text': self._partial(generated),
                        'prob': round(probability, 6),
                        'rank': rank,
                        'attention': [round(value, 6) for value in attention],
                    }
                translation = self._partial(generated)
                translations[line_index] = translation
                yield {
                    'type': 'line_done',
                    'line': line_index,
                    'translation': translation,
                    'tokens': [self.translator.tgt_vocab.tokens[i] for i in generated],
                    'seconds': round(time.perf_counter() - line_started, 3),
                    'truncated': truncated,
                }
            yield {
                'type': 'done',
                'translations': translations,
                'seconds': round(time.perf_counter() - started, 3),
            }


def load_translator(checkpoint, device='auto'):
    """Load either checkpoint family, choosing the class the trainer wrote."""
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f'找不到检查点：{path}')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    kind = 'gru' if saved.get('model_type') == 'gru' else 'lstm'
    translator_class = GRUTranslator if kind == 'gru' else Translator
    return translator_class(path, device, saved=saved), kind, saved


def resolve_checkpoints(values):
    """Expand `--checkpoint` values into an ordered list of checkpoint paths.

    `auto` keeps every existing default checkpoint, so an installation with both
    families gets a working switcher while one with a single checkpoint still
    starts.  Duplicates are dropped so the same file is never loaded twice.
    """
    values = list(values or ['auto'])
    resolved = []
    for value in values:
        if value == 'auto':
            found = [Path(path) for path in DEFAULT_CHECKPOINTS.values() if Path(path).is_file()]
            if not found:
                raise FileNotFoundError(
                    '未找到默认检查点，请先训练模型，或使用 --checkpoint 指定 '
                    + ' 或 '.join(DEFAULT_CHECKPOINTS.values()))
            resolved.extend(found)
        else:
            resolved.append(Path(value))
    unique, seen = [], set()
    for path in resolved:
        key = path.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def read_examples(limit=5):
    path = Path(__file__).with_name('examples.txt')
    try:
        rows = path.read_text(encoding='utf-8-sig').splitlines()
    except OSError:
        return FALLBACK_EXAMPLES[:limit]
    examples = []
    for row in rows[1:]:
        sentence = row.split('\t')[0].strip()
        if sentence:
            examples.append(sentence)
        if len(examples) == limit:
            break
    return examples or FALLBACK_EXAMPLES[:limit]


def describe(translator, kind, checkpoint, saved, max_length):
    config = saved.get('config') or {}
    src, tgt = translator.meta['src_lang'], translator.meta['tgt_lang']
    return {
        'type': kind,
        'name': kind.upper(),
        'embedding_dim': config.get('embedding_dim'),
        'hidden_dim': config.get('hidden_dim'),
        'num_layers': config.get('num_layers'),
        'epoch': saved.get('epoch'),
        'checkpoint': checkpoint.as_posix(),
        'src_lang': src,
        'tgt_lang': tgt,
        'src_name': LANGUAGE_NAMES.get(src, src),
        'tgt_name': LANGUAGE_NAMES.get(tgt, tgt),
        'device': str(translator.device),
        'vocab_sizes': [len(translator.src_vocab.tokens), len(translator.tgt_vocab.tokens)],
        'max_length': max_length,
    }


class ChatModels:
    """The loaded translators behind one shared inference lock.

    The first checkpoint wins the default slot; every request may still name
    another id explicitly, so switching is a property of the request rather
    than of the process.
    """

    def __init__(self, chats, infos, lock=None):
        if not chats:
            raise ValueError('没有可用的模型')
        self.chats = dict(chats)
        self.infos = dict(infos)
        self.lock = lock or threading.Lock()
        self.default = next(iter(self.chats))

    @property
    def max_length(self):
        return max(chat.max_length for chat in self.chats.values())

    @property
    def names(self):
        return '、'.join(self.infos[kind]['name'] for kind in self.chats)

    def ids(self):
        return list(self.chats)

    def get(self, model=None):
        """Return the translator for `model`; None means the default one."""
        if model is None:
            model = self.default
        try:
            return self.chats[model]
        except (KeyError, TypeError):
            raise ValueError(f'未知模型：{model}；可选 {self.names}') from None

    def status(self):
        return {
            'models': [dict(info, id=kind) for kind, info in self.infos.items()],
            'default_model': self.default,
            'max_length': self.max_length,
        }


def load_chat_models(checkpoints, device='auto', max_length=100):
    """Load each checkpoint once and return a switchable model registry.

    A broken or duplicate checkpoint is reported instead of aborting, so one
    missing family still leaves the other usable.  Loading fails only when no
    model at all could be read.
    """
    lock = threading.Lock()
    chats, infos, failures = {}, {}, []
    for checkpoint in checkpoints:
        path = Path(checkpoint)
        try:
            translator, kind, saved = load_translator(path, device)
        except (OSError, ValueError, RuntimeError, EOFError, KeyError) as exc:
            failures.append((path, str(exc)))
            continue
        if kind in chats:
            failures.append((path, f'已经加载过 {kind.upper()} 模型，跳过多余的检查点'))
            continue
        chats[kind] = ChatTranslator(translator, kind, max_length, lock)
        infos[kind] = describe(translator, kind, path, saved, max_length)
    if not chats:
        detail = '；'.join(f'{path}：{exc}' for path, exc in failures)
        raise FileNotFoundError(detail or '没有提供检查点')
    return ChatModels(chats, infos, lock), failures


def create_app(models):
    app = Flask(__name__)
    app.config['JSON_AS_ASCII'] = False

    @app.get('/')
    def index():
        return render_template('index.html')

    @app.get('/api/status')
    def status():
        payload = models.status()
        payload['examples'] = read_examples()
        return jsonify(payload)

    @app.post('/api/translate')
    def translate():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({'error': '请求体必须是 JSON'}), 400
        text = payload.get('text')
        if not isinstance(text, str) or not text.strip():
            return jsonify({'error': '请输入要翻译的句子'}), 400
        if len(text) > MAX_TEXT_CHARS:
            return jsonify({'error': f'输入过长，最多 {MAX_TEXT_CHARS} 个字符'}), 400
        model = payload.get('model')
        if model is not None and (not isinstance(model, str) or not model):
            return jsonify({'error': 'model 必须是模型标识，例如 lstm 或 gru'}), 400
        try:
            chat = models.get(model)
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        max_length = payload.get('max_length', chat.max_length)
        if not isinstance(max_length, int) or isinstance(max_length, bool) or not 1 <= max_length <= 500:
            return jsonify({'error': 'max_length 必须是 1 到 500 之间的整数'}), 400
        try:
            stream = chat.stream(text.strip(), max_length)
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400

        def generate():
            try:
                for event in stream:
                    yield sse(event)
            except Exception as exc:  # surfaced in the chat bubble
                app.logger.exception('Translation failed')
                yield sse({'type': 'error', 'message': f'翻译失败：{exc}'})

        return Response(generate(), mimetype='text/event-stream', headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no',
            'Connection': 'keep-alive',
        })

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', action='append', metavar='PATH',
                        help='检查点路径，可重复指定以同时加载 LSTM 与 GRU；'
                             '默认 auto 加载所有存在的 checkpoints/en-de 与 checkpoints/en-de-gru')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--max-length', type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.max_length <= 500:
        parser.error('端口或最大生成长度超出范围')
    try:
        checkpoints = resolve_checkpoints(args.checkpoint)
        models, failures = load_chat_models(checkpoints, args.device, args.max_length)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f'启动失败：{exc}')
    for path, message in failures:
        print(f'未加载 {path}：{message}', file=sys.stderr, flush=True)
    app = create_app(models)
    default = models.get()
    info = models.infos[models.default]
    print(f'默认模型：{info["name"]}  方向：{info["src_lang"]} -> {info["tgt_lang"]}  '
          f'设备：{default.device}', flush=True)
    for model_id in models.chats:
        model_info = models.infos[model_id]
        epoch = f'第 {model_info["epoch"]} 轮' if model_info.get('epoch') else '未记录轮次'
        print(f'  {model_info["name"]}：{epoch} · {model_info["checkpoint"]}', flush=True)
    if len(models.chats) > 1:
        print(f'可在界面右上角切换：{models.names}', flush=True)
    print(f'聊天界面：http://{args.host}:{args.port}', flush=True)
    try:
        app.run(host=args.host, port=args.port, debug=False, threaded=True)
    except OSError as exc:
        raise SystemExit(f'无法启动服务：{exc}\n端口 {args.port} 可能已被占用，请用 --port 换一个端口。')


if __name__ == '__main__':
    main()
