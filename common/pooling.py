"""Pooling: one vector per sequence from per-token hidden states.

    z = sum_t m_t h_t / max(1, sum_t m_t)      m = pad_mask (1 = real token)
"""


def masked_mean_pool(h, pad_mask):
    """Mean of the hidden states over real tokens only.

    Args:
        h:        (B, T, D) hidden states
        pad_mask: (B, T)    1 = real, 0 = padding

    Returns:
        (B, D) one vector per sequence
    """
    mask = pad_mask.unsqueeze(-1).float()          # (B, T, 1), broadcasts over D
    summed = (h * mask).sum(dim=1)                 # (B, D), padding contributes 0
    count = mask.sum(dim=1).clamp(min=1)           # (B, 1), number of real tokens, never 0
    return summed / count                          # (B, D)
