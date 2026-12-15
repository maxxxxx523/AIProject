"""Small training checks, including CUDA AMP when available."""
import importlib.util
import json
import math
from pathlib import Path
import shutil
import unittest
import uuid
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch is not installed')
class TrainingTests(unittest.TestCase):
    def setUp(self):
        import torch
        from data import PAD, collate_batch
        from model import Seq2Seq
        self.torch = torch
        self.model = Seq2Seq(8, 8, embedding_dim=8, hidden_dim=8, num_layers=1, dropout=0)
        self.batch = collate_batch([
            {'src': [2, 4, 3], 'tgt': [2, 5, 3]},
            {'src': [2, 5, 6, 3], 'tgt': [2, 6, 5, 3]},
        ])
        self.criterion = torch.nn.CrossEntropyLoss(ignore_index=PAD, reduction='sum')

    def check_update(self, device, scaler=None):
        from train import run_epoch
        torch = self.torch
        self.model.to(device)
        optimizer = torch.optim.Adam(self.model.parameters())
        before = self.model.output.weight.detach().clone()
        loss = run_epoch(self.model, [self.batch], self.criterion, device, optimizer,
                         log_every=0, scaler=scaler)
        self.assertTrue(math.isfinite(loss))
        self.assertFalse(torch.equal(before, self.model.output.weight))
        after = self.model.output.weight.detach().clone()
        validation = run_epoch(self.model, [self.batch], self.criterion, device, scaler=scaler)
        self.assertTrue(math.isfinite(validation))
        torch.testing.assert_close(after, self.model.output.weight, rtol=0, atol=0)

    def test_float32_update_and_validation(self):
        self.check_update(self.torch.device('cpu'))

    def test_amp_update_and_validation(self):
        torch = self.torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is unavailable')
        self.check_update(torch.device('cuda'), torch.amp.GradScaler('cuda', init_scale=128))

    def test_amp_overflow_skips_update(self):
        from train import run_epoch
        torch = self.torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA is unavailable')
        self.model.cuda()
        optimizer = torch.optim.Adam(self.model.parameters())
        scaler = torch.amp.GradScaler('cuda', init_scale=128)
        before = [p.detach().clone() for p in self.model.parameters()]
        hook = self.model.output.weight.register_hook(lambda grad: torch.full_like(grad, float('inf')))
        try:
            run_epoch(self.model, [self.batch], self.criterion, torch.device('cuda'), optimizer,
                      log_every=0, scaler=scaler)
        finally:
            hook.remove()
        self.assertLess(scaler.get_scale(), 128)
        for old, current in zip(before, self.model.parameters()):
            torch.testing.assert_close(old, current, rtol=0, atol=0)

    def scratch_directory(self):
        # Freshly created system temp directories are not writable under every
        # Windows sandbox profile; keep the scratch data beside this test file.
        path = Path(__file__).resolve().parent / f'tmp-train-{uuid.uuid4().hex}'
        path.mkdir()
        self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        return path

    def write_data(self, root):
        from data import SPECIALS
        data = root / 'data'
        data.mkdir()
        (data / 'meta.json').write_text(json.dumps({'src_lang': 'en', 'tgt_lang': 'de'}))
        for lang in ('en', 'de'):
            (data / f'{lang}_vocab.json').write_text(json.dumps(SPECIALS + ['word']))
        for split in ('train', 'valid'):
            (data / f'{split}.jsonl').write_text(json.dumps({'src': [2, 4, 3], 'tgt': [2, 4, 3]}) + '\n')
        return data

    def train(self, argv):
        from train import main
        with patch('sys.argv', argv):
            main()

    def test_checkpoint_resume_with_and_without_scaler(self):
        torch = self.torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        root = self.scratch_directory()
        data = self.write_data(root)
        output = root / 'output'
        base = ['train.py', '--model', 'lstm', '--data', str(data), '--output', str(output),
                '--device', device, '--embedding-dim', '8', '--hidden-dim', '8',
                '--num-layers', '1', '--dropout', '0', '--log-every', '0']
        self.train(base + ['--epochs', '1'])
        last = output / 'last.pt'
        # Older FP32 checkpoints have no scaler or model_type key.
        checkpoint = torch.load(last, weights_only=True)
        self.assertEqual(checkpoint['model_type'], 'lstm')
        checkpoint.pop('scaler')
        checkpoint.pop('model_type')
        torch.save(checkpoint, last)
        amp = ['--amp'] if device == 'cuda' else []
        for epoch in (2, 3):
            self.train(base + ['--resume', str(last), '--epochs', str(epoch)] + amp)
            checkpoint = torch.load(last, weights_only=True)
            self.assertEqual(checkpoint['epoch'], epoch)
            if amp:
                self.assertTrue(checkpoint['scaler'])
        self.assertEqual(len((output / 'history.jsonl').read_text().splitlines()), 3)

    def test_model_menu_defaults_and_validation(self):
        from train import prompt_model
        with patch('builtins.input', return_value=''):
            self.assertEqual(prompt_model(), 'lstm')
        with patch('builtins.input', side_effect=['x', '2']):
            self.assertEqual(prompt_model(), 'gru')
        with patch('builtins.input', side_effect=['gru']):
            self.assertEqual(prompt_model(), 'gru')
        with patch('builtins.input', side_effect=EOFError):
            self.assertEqual(prompt_model(), 'lstm')

    def test_fresh_run_uses_menu_selection(self):
        root = self.scratch_directory()
        data = self.write_data(root)
        output = root / 'menu'
        with patch('builtins.input', return_value='2'):
            self.train(['train.py', '--data', str(data), '--output', str(output),
                        '--device', 'cpu', '--embedding-dim', '8', '--hidden-dim', '8',
                        '--num-layers', '1', '--dropout', '0', '--log-every', '0',
                        '--epochs', '1'])
        saved = self.torch.load(output / 'last.pt', weights_only=True)
        self.assertEqual(saved['model_type'], 'gru')

    def test_gru_training_resume_and_family_guard(self):
        torch = self.torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        amp = ['--amp'] if device == 'cuda' else []
        root = self.scratch_directory()
        data = self.write_data(root)
        output = root / 'gru'
        base = ['train.py', '--model', 'gru', '--data', str(data), '--device', device,
                '--embedding-dim', '8', '--hidden-dim', '8', '--num-layers', '1',
                '--dropout', '0', '--log-every', '0']
        self.train(base + ['--output', str(output), '--epochs', '1'] + amp)
        last = output / 'last.pt'
        checkpoint = torch.load(last, weights_only=True)
        self.assertEqual(checkpoint['model_type'], 'gru')
        # Omitting --model and --output infers both from the checkpoint path.
        self.train(['train.py', '--resume', str(last), '--data', str(data),
                    '--device', device, '--epochs', '2'] + amp)
        checkpoint = torch.load(last, weights_only=True)
        self.assertEqual(checkpoint['epoch'], 2)
        self.assertEqual(checkpoint['scaler'] is not None, bool(amp))
        with self.assertRaises(SystemExit):
            self.train(['train.py', '--model', 'lstm', '--resume', str(last),
                        '--data', str(data), '--device', device, '--epochs', '3'])


if __name__ == '__main__':
    unittest.main()
