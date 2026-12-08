"""JEPA predictor: from the context embedding and the gap, predict the target embedding.

    z_pred = FFN(z_context + gap_emb(gap))      (B, D), (B,) -> (B, D)

The gap goes here, not into the encoder, so z_context stays a clean summary of the past.
"""
import torch.nn as nn


class Predictor(nn.Module):
    def __init__(self, dim, hidden, max_gap):
        """
        Args:
            dim:     embedding size D (= encoder dim)
            hidden:  hidden size of the MLP
            max_gap: largest gap value; gaps 0..max_gap get one vector each
        """
        super().__init__()                                  # registers the layers below
        self.dim = dim
        self.max_gap = max_gap
        self.gap_emb = nn.Embedding(max_gap + 1, dim)       # (max_gap + 1, D) table
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),                         # (B, D) -> (B, hidden)
            nn.GELU(),
            nn.Linear(hidden, dim),                         # (B, hidden) -> (B, D)
        )

    def forward(self, z_c, gap):
        """
        Args:
            z_c: (B, D) pooled context embedding
            gap: (B,)   LongTensor, values in [0, max_gap]

        Returns:
            (B, D) predicted target embedding
        """
        return self.ffn(z_c + self.gap_emb(gap))            # (B, D) + (B, D) -> (B, D)
