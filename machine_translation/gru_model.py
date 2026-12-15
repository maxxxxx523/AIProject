"""Bidirectional GRU encoder, additive attention and GRU decoder."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from data import PAD, BOS, EOS


class GRUSeq2Seq(nn.Module):
    """Sequence-to-sequence translator whose recurrent cells are all GRUs."""

    def __init__(self, src_vocab_size, tgt_vocab_size, embedding_dim=256,
                 hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.src_embedding = nn.Embedding(src_vocab_size, embedding_dim, padding_idx=PAD)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, embedding_dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.GRU(embedding_dim, hidden_dim, num_layers, batch_first=True,
                              bidirectional=True, dropout=recurrent_dropout)
        # A GRU has no cell state: map the two final directions onto every decoder layer.
        self.bridge = nn.Linear(hidden_dim * 2, hidden_dim * num_layers)
        self.key = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.energy = nn.Linear(hidden_dim, 1, bias=False)
        self.decoder = nn.GRU(embedding_dim + hidden_dim * 2, hidden_dim, num_layers,
                              batch_first=True, dropout=recurrent_dropout)
        self.output = nn.Linear(hidden_dim * 3 + embedding_dim, tgt_vocab_size)

    def encode(self, source, lengths):
        embedded = self.dropout(self.src_embedding(source))
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, hidden = self.encoder(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=source.size(1))
        # The last layer is stored as (forward, backward) in the final two slots.
        combined = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        state = torch.tanh(self.bridge(combined))
        state = state.view(source.size(0), self.num_layers, self.hidden_dim).transpose(0, 1)
        return encoded, self.key(encoded), source.ne(PAD), state.contiguous()

    def step(self, token, state, encoded, keys, mask):
        query = self.query(state[-1]).unsqueeze(1)
        scores = self.energy(torch.tanh(keys + query)).squeeze(-1)
        weights = scores.masked_fill(~mask, float('-inf')).softmax(dim=1)
        context = torch.bmm(weights.unsqueeze(1), encoded).squeeze(1)
        embedded = self.dropout(self.tgt_embedding(token))
        decoded, state = self.decoder(torch.cat([embedded, context], dim=-1).unsqueeze(1), state)
        logits = self.output(self.dropout(torch.cat([decoded.squeeze(1), context, embedded], dim=-1)))
        return logits, state

    def forward(self, source, lengths, target):
        encoded, keys, mask, state = self.encode(source, lengths)
        # Teacher forcing: the token at each position predicts the next one.
        outputs = []
        for step in range(target.size(1) - 1):
            logits, state = self.step(target[:, step], state, encoded, keys, mask)
            outputs.append(logits)
        return torch.stack(outputs, dim=1)

    @torch.inference_mode()
    def generate(self, source, lengths, max_length=100):
        encoded, keys, mask, state = self.encode(source, lengths)
        token = torch.full((source.size(0),), BOS, dtype=torch.long, device=source.device)
        finished = torch.zeros_like(token, dtype=torch.bool)
        predictions = []
        for _ in range(max_length):
            logits, state = self.step(token, state, encoded, keys, mask)
            logits[:, [PAD, BOS]] = float('-inf')
            token = logits.argmax(dim=-1)
            token = torch.where(finished, torch.full_like(token, EOS), token)
            predictions.append(token)
            finished |= token.eq(EOS)
            if finished.all():
                break
        return torch.stack(predictions, dim=1)
