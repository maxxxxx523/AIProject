"""Streaming, model switching and HTTP checks for the chat UI; no training required."""
import importlib.util
import json
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_FLASK = importlib.util.find_spec('flask') is not None
TOKENS = ['<pad>', '<unk>', '<bos>', '<eos>', 'hello', 'world', 'hallo', 'welt', '.']
CONFIG = dict(src_vocab_size=len(TOKENS), tgt_vocab_size=len(TOKENS),
              embedding_dim=8, hidden_dim=8, num_layers=1, dropout=0.0)


def make_checkpoint(directory, kind):
    import torch
    from data import Vocab
    from gru_model import GRUSeq2Seq
    from model import Seq2Seq

    model = (GRUSeq2Seq if kind == 'gru' else Seq2Seq)(**CONFIG)
    saved = {
        'model': model.state_dict(),
        'config': CONFIG,
        'model_type': kind,
        'meta': {'src_lang': 'en', 'tgt_lang': 'de'},
        'src_vocab': Vocab(TOKENS).tokens,
        'tgt_vocab': Vocab(TOKENS).tokens,
        'epoch': 1,
    }
    path = Path(directory) / f'chat-test-{kind}.pt'
    torch.save(saved, path)
    return path


@unittest.skipUnless(HAS_TORCH and HAS_FLASK, 'PyTorch and Flask are required')
class ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep the temporary checkpoints beside this file: freshly created
        # directories are not writable under every Windows sandbox profile.
        cls.paths = {kind: make_checkpoint(Path(__file__).resolve().parent, kind)
                     for kind in ('lstm', 'gru')}

    @classmethod
    def tearDownClass(cls):
        for path in cls.paths.values():
            path.unlink(missing_ok=True)

    def make_chat(self, kind='gru', max_length=4, eos_bias=-100.0):
        import torch
        from chat_app import ChatTranslator, load_translator

        translator, loaded, _ = load_translator(self.paths[kind], 'cpu')
        self.assertEqual(loaded, kind)
        # Force or forbid EOS so the assertions do not depend on random weights.
        with torch.no_grad():
            translator.model.output.bias[3] = eos_bias
        return ChatTranslator(translator, kind, max_length)

    def make_models(self, max_length=4, eos_bias=-100.0):
        import torch
        from chat_app import load_chat_models

        models, failures = load_chat_models(
            [self.paths['lstm'], self.paths['gru']], 'cpu', max_length)
        self.assertEqual(failures, [])
        with torch.no_grad():
            for chat in models.chats.values():
                chat.model.output.bias[3] = eos_bias
        return models

    def test_both_checkpoint_families_load(self):
        from chat_app import load_translator

        for kind in ('lstm', 'gru'):
            _, loaded, saved = load_translator(self.paths[kind], 'cpu')
            self.assertEqual(loaded, kind)
            self.assertEqual(saved['meta']['tgt_lang'], 'de')

    def test_stream_reports_each_token_and_attention(self):
        chat = self.make_chat('gru', 3)
        events = list(chat.stream('hello world', 3))
        self.assertEqual(events[0]['type'], 'thinking')
        self.assertEqual(events[1]['type'], 'line')
        self.assertEqual(events[1]['tokens'], ['hello', 'world'])
        self.assertEqual(events[-1]['type'], 'done')
        tokens = [event for event in events if event['type'] == 'token']
        self.assertEqual(len(tokens), 3)
        for event in tokens:
            self.assertGreaterEqual(event['prob'], 0.0)
            self.assertLessEqual(event['prob'], 1.0)
            self.assertEqual(len(event['attention']), 2)
            self.assertAlmostEqual(sum(event['attention']), 1.0, places=4)
        self.assertTrue(events[-1]['translations'][0])
        line_done = [event for event in events if event['type'] == 'line_done'][0]
        self.assertTrue(line_done['truncated'])

    def test_lstm_checkpoint_streams_too(self):
        chat = self.make_chat('lstm', 2)
        events = list(chat.stream('hello', 2))
        self.assertEqual(len([event for event in events if event['type'] == 'token']), 2)
        self.assertEqual(events[-1]['translations'][0], events[-2]['translation'])

    def test_generation_stops_at_eos(self):
        chat = self.make_chat('gru', 5, eos_bias=10.0)
        events = list(chat.stream('hello', 5))
        self.assertFalse([event for event in events if event['type'] == 'token'])
        line_done = [event for event in events if event['type'] == 'line_done'][0]
        self.assertFalse(line_done['truncated'])
        self.assertEqual(line_done['translation'], '')

    def test_blank_input_is_rejected(self):
        chat = self.make_chat('lstm', 2)
        with self.assertRaises(ValueError):
            list(chat.stream('   \n  ', 2))

    def test_blank_lines_are_preserved(self):
        chat = self.make_chat('gru', 2)
        events = list(chat.stream('hello\n\nworld', 2))
        lines = [event for event in events if event['type'] == 'line']
        self.assertEqual([event['line'] for event in lines], [0, 2])
        self.assertEqual(len(events[-1]['translations']), 3)
        self.assertEqual(events[-1]['translations'][1], '')

    def test_unknown_source_words_are_flagged(self):
        chat = self.make_chat('gru', 1)
        events = list(chat.stream('hello zzz', 1))
        line = [event for event in events if event['type'] == 'line'][0]
        self.assertEqual(line['ids'][1], 1)
        self.assertEqual(line['unks'], 1)

    def test_registry_switches_between_loaded_models(self):
        models = self.make_models(1)
        self.assertEqual(models.ids(), ['lstm', 'gru'])
        self.assertEqual(models.names, 'LSTM、GRU')
        self.assertIs(models.get(), models.chats['lstm'])
        self.assertIs(models.get('lstm'), models.chats['lstm'])
        self.assertIs(models.get('gru'), models.chats['gru'])
        # One lock is shared so two models never run at the same time.
        self.assertIs(models.chats['lstm'].lock, models.chats['gru'].lock)
        with self.assertRaises(ValueError) as raised:
            models.get('transformer')
        self.assertIn('transformer', str(raised.exception))

    def test_missing_or_duplicate_checkpoints_do_not_block_loading(self):
        from chat_app import load_chat_models

        models, failures = load_chat_models(
            [self.paths['lstm'], self.paths['lstm'], Path('missing-chat-test.pt')], 'cpu', 2)
        self.assertEqual(models.ids(), ['lstm'])
        self.assertEqual(len(failures), 2)
        with self.assertRaises(FileNotFoundError):
            load_chat_models([Path('missing-chat-test.pt')], 'cpu', 2)

    def test_single_checkpoint_still_works(self):
        from chat_app import create_app, load_chat_models

        models, failures = load_chat_models([self.paths['gru']], 'cpu', 2)
        self.assertEqual(failures, [])
        self.assertEqual(models.ids(), ['gru'])
        payload = create_app(models).test_client().get('/api/status').get_json()
        self.assertEqual(payload['default_model'], 'gru')
        self.assertEqual(len(payload['models']), 1)

    def test_http_endpoints_stream_events(self):
        from chat_app import create_app

        app = create_app(self.make_models(3))
        client = app.test_client()

        page = client.get('/')
        self.assertEqual(page.status_code, 200)
        self.assertIn('英德机器翻译', page.get_data(as_text=True))
        self.assertIn('model-switch', page.get_data(as_text=True))

        status = client.get('/api/status')
        self.assertEqual(status.status_code, 200)
        payload = status.get_json()
        self.assertEqual([model['id'] for model in payload['models']], ['lstm', 'gru'])
        self.assertEqual([model['name'] for model in payload['models']], ['LSTM', 'GRU'])
        self.assertEqual(payload['default_model'], 'lstm')
        self.assertEqual(payload['max_length'], 3)
        self.assertTrue(payload['examples'])

        self.assertEqual(client.post('/api/translate', json={}).status_code, 400)
        self.assertEqual(client.post('/api/translate', json={'text': '  '}).status_code, 400)
        self.assertEqual(client.post('/api/translate', json={'text': 'hi', 'max_length': 0}).status_code, 400)
        self.assertEqual(client.post('/api/translate', json={'text': 'hi', 'model': 3}).status_code, 400)

        unknown = client.post('/api/translate', json={'text': 'hello', 'model': 'transformer'})
        self.assertEqual(unknown.status_code, 400)
        self.assertIn('transformer', unknown.get_json()['error'])

        for model_id in ('lstm', 'gru'):
            response = client.post(
                '/api/translate', json={'text': 'hello world', 'model': model_id}, buffered=False)
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.content_type.startswith('text/event-stream'))
            events = [json.loads(chunk[len('data:'):])
                      for chunk in response.get_data(as_text=True).split('\n\n')
                      if chunk.startswith('data:')]
            self.assertEqual(events[0]['type'], 'thinking')
            self.assertEqual(events[0]['model'], model_id)
            self.assertEqual(events[-1]['type'], 'done')
            self.assertTrue(events[-1]['translations'][0])

        # Omitting the model keeps the default (the first loaded checkpoint).
        default = client.post('/api/translate', json={'text': 'hello'}, buffered=False)
        self.assertEqual(default.status_code, 200)
        default_events = [json.loads(chunk[len('data:'):])
                          for chunk in default.get_data(as_text=True).split('\n\n')
                          if chunk.startswith('data:')]
        self.assertEqual(default_events[0]['model'], 'lstm')


if __name__ == '__main__':
    unittest.main()
