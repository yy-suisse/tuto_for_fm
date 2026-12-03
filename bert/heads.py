"""MLM head: maps each position's D-vector to V vocabulary scores.

    logits_t = W h_t + b,   W: (V, D), b: (V,)

No softmax here: the loss (cross-entropy) takes raw logits.
"""
import torch.nn as nn


class MLMHead(nn.Module):
    def __init__(self, dim, vocab_size):
        super().__init__()
        self.proj = nn.Linear(dim, vocab_size)    # D -> V

    def forward(self, h):
        """h: (B, T, D) -> logits: (B, T, V)"""
        return self.proj(h)
