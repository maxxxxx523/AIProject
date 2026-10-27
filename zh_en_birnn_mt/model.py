from __future__ import annotations

import random
from typing import Optional

import torch
from torch import nn


class BiGRUEncoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, layers: int, dropout: float, pad_idx: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(emb_dim, hidden_dim, layers, dropout=dropout if layers > 1 else 0.0, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.layers = layers
        self.hidden_dim = hidden_dim

    def forward(self, src: torch.Tensor, lengths: torch.Tensor):
        embedded = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), enforce_sorted=False)
        packed_out, hidden = self.gru(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_out)
        # [layers*2, batch, hidden] -> merge forward/backward directions.
        hidden = hidden.view(self.layers, 2, src.size(1), self.hidden_dim).sum(dim=1)
        return outputs, hidden


class GRUDecoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, layers: int, dropout: float, pad_idx: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(emb_dim, hidden_dim, layers, dropout=dropout if layers > 1 else 0.0)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token: torch.Tensor, hidden: torch.Tensor):
        embedded = self.dropout(self.embedding(token.unsqueeze(0)))
        output, hidden = self.gru(embedded, hidden)
        return self.fc_out(output.squeeze(0)), hidden


class Seq2Seq(nn.Module):
    def __init__(self, encoder: BiGRUEncoder, decoder: GRUDecoder, device: torch.device, bos_idx: int, eos_idx: int):
        super().__init__()
        self.encoder, self.decoder, self.device = encoder, decoder, device
        self.bos_idx, self.eos_idx = bos_idx, eos_idx

    def forward(self, src, src_lengths, trg, teacher_forcing_ratio=0.5):
        batch = src.size(1)
        outputs = torch.zeros(trg.size(0), batch, self.decoder.fc_out.out_features, device=self.device)
        _, hidden = self.encoder(src, src_lengths)
        token = trg[0]
        for t in range(1, trg.size(0)):
            output, hidden = self.decoder(token, hidden)
            outputs[t] = output
            token = trg[t] if random.random() < teacher_forcing_ratio else output.argmax(1)
        return outputs

    @torch.no_grad()
    def greedy_decode(self, src, src_lengths, max_len: int):
        _, hidden = self.encoder(src, src_lengths)
        batch = src.size(1)
        token = torch.full((batch,), self.bos_idx, dtype=torch.long, device=self.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=self.device)
        result = []
        for _ in range(max_len):
            output, hidden = self.decoder(token, hidden)
            token = output.argmax(1)
            # Keep finished sequences at EOS while other batch items decode.
            # This prevents extra tokens after EOS when the method is used
            # with a batch larger than one.
            token = torch.where(finished, torch.full_like(token, self.eos_idx), token)
            result.append(token)
            finished |= token == self.eos_idx
            if torch.all(finished):
                break
        return torch.stack(result) if result else torch.empty((0, src.size(1)), dtype=torch.long, device=self.device)
