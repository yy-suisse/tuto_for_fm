"""Attention layers.

Shape convention
----------------
B : batch size
T : sequence length
D : model dimension
H : number of heads
dh: head dimension = D / H
"""
import torch
import torch.nn as nn


def scaled_dot_product_attention(q, k, v, mask=None):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + mask) V

    Args:
        q, k, v: (..., T, d)   any leading dims, e.g. (B, T, d) or (B, H, T, d)
        mask:    broadcastable to (..., T, T); 1 = keep key, 0 = ignore key (padding)

    Returns:
        output:  (..., T, d)
        weights: (..., T, T)   each row sums to 1
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / d_k ** 0.5          # (..., T, T)
    if mask is not None:
        # padded keys get -inf -> weight 0 after softmax
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = torch.softmax(scores, dim=-1)                 # normalize over keys (each query row)
    output = weights @ v                                    # (..., T, d)
    return output, weights


class MultiHeadAttention(nn.Module):
    """MHA(X) = Concat(head_1, ..., head_H) W_O,  head_h = Attn(X W_Q_h, X W_K_h, X W_V_h)"""

    def __init__(self, dim, num_heads):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        # one projection of size D each; the H heads are slices of it
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def _split(self, x):
        """(B, T, D) -> (B, H, T, dh): heads become a batch-like dimension."""
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge(self, x):
        """(B, H, T, dh) -> (B, T, D): concatenate the heads back."""
        B, H, T, dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, H * dh)

    def forward(self, x, mask=None):
        """
        Args:
            x:    (B, T, D)
            mask: (B, T), 1 = real token, 0 = padding

        Returns:
            out:     (B, T, D)
            weights: (B, H, T, T)
        """
        B, T, _ = x.shape
        q = self._split(self.q_proj(x))          # (B, H, T, dh)
        k = self._split(self.k_proj(x))          # (B, H, T, dh)
        v = self._split(self.v_proj(x))          # (B, H, T, dh)

        if mask is not None:
            mask = mask.view(B, 1, 1, T)         # broadcast over heads and queries

        out, weights = scaled_dot_product_attention(q, k, v, mask)   # (B, H, T, dh), (B, H, T, T)
        out = self.out_proj(self._merge(out))                         # (B, T, D)
        return out, weights
