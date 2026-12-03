"""One transformer encoder block (post-LayerNorm, as in the original BERT).

    h = LN(x + Dropout(MHA(x, mask)))
    y = LN(h + Dropout(FFN(h)))
    FFN(h) = W2 GELU(W1 h + b1) + b2
"""
import torch.nn as nn

from common.attention import MultiHeadAttention


class EncoderBlock(nn.Module):
    def __init__(self, dim, num_heads, ff_dim, dropout=0.1):
        """
        Args:
            dim:       model dimension D
            num_heads: number of attention heads H
            ff_dim:    hidden size of the feed-forward network (usually 4 * D)
            dropout:   dropout rate after each sub-layer
        """
        super().__init__()
        self.attn = MultiHeadAttention(dim, num_heads)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim),   # D -> D_ff (expand)
            nn.GELU(),
            nn.Linear(ff_dim, dim),   # D_ff -> D (shrink back)
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """x: (B, T, D), mask: (B, T) -> y: (B, T, D)"""
        attn_out, _ = self.attn(x, mask)              # (B, T, D); attention weights not needed here
        h = self.norm1(x + self.drop(attn_out))       # residual 1 + LayerNorm
        y = self.norm2(h + self.drop(self.ff(h)))     # residual 2 + LayerNorm
        return y
