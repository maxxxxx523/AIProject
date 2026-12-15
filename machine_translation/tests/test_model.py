"""Forward/inference checks only: these tests do not train a model."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch is not installed')
class ModelTests(unittest.TestCase):
    def test_padding_does_not_change_valid_encoder_states(self):
        import torch
        from model import Seq2Seq
        model = Seq2Seq(20, 25, embedding_dim=8, hidden_dim=12, num_layers=2, dropout=0).eval()
        with torch.inference_mode():
            source = torch.tensor([[2, 5, 3, 0], [2, 7, 8, 3]])
            lengths = torch.tensor([3, 4])
            batched, _, mask, _ = model.encode(source, lengths)
            single, _, _, _ = model.encode(source[:1, :3], lengths[:1])
            torch.testing.assert_close(batched[:1, :3], single, atol=1e-6, rtol=1e-5)
            self.assertFalse(mask[0, 3].item())
            target = torch.tensor([[2, 9, 3, 0], [2, 10, 11, 3]])
            logits = model(source, lengths, target)
            self.assertEqual(tuple(logits.shape), (2, 3, 25))
            self.assertTrue(torch.isfinite(logits).all().item())

    def test_generation_stops_at_eos(self):
        import torch
        from model import Seq2Seq
        model = Seq2Seq(10, 12, embedding_dim=4, hidden_dim=6, num_layers=1, dropout=0).eval()
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.zero_()
            model.output.bias[3] = 10
        predicted = model.generate(torch.tensor([[2, 4, 3]]), torch.tensor([3]), 8)
        self.assertEqual(predicted.tolist(), [[3]])


if __name__ == '__main__':
    unittest.main()
