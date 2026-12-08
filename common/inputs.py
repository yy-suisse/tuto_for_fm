"""Input adapters: turn raw data into (B, T, D) and add learned positions.

Only the adapter depends on the data type; the encoder never does.

    Discrete  : h_t = E[x_t] + P[t]         E: (V, D) embedding table
    Continuous: h_t = W x_t + b + P[t]      W: (F, D) linear projection
    P: (max_len, D) learned positional table
"""
import torch
import torch.nn as nn


class TokenInput(nn.Module):
    """For discrete items (token IDs)."""

    def __init__(self, vocab_size, dim, max_len):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_len, dim)

    def forward(self, ids):
        """ids: (B, T) int64 -> (B, T, D)"""
        T = ids.size(1)
        assert T <= self.max_len, f"sequence length {T} > max_len {self.max_len}"
        pos = torch.arange(T, device=ids.device)          # (T,), same device as input
        return self.tok_emb(ids) + self.pos_emb(pos)      # (B, T, D) + (T, D) broadcast


class FeatureInput(nn.Module):
    """For continuous items (a feature vector per position)."""

    def __init__(self, in_dim, dim, max_len):
        super().__init__()
        self.in_dim = in_dim
        self.dim = dim
        self.max_len = max_len
        self.proj = nn.Linear(in_dim, dim)
        self.pos_emb = nn.Embedding(max_len, dim)

    def forward(self, x):
        """x: (B, T, F) float -> (B, T, D)"""
        T, F = x.size(1), x.size(2)
        assert T <= self.max_len, f"sequence length {T} > max_len {self.max_len}"
        assert F == self.in_dim, f"feature size {F} != in_dim {self.in_dim}"
        pos = torch.arange(T, device=x.device)            # (T,)
        return self.proj(x) + self.pos_emb(pos)           # (B, T, D) + (T, D) broadcast
