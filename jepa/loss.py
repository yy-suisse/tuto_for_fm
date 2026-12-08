"""Pooling (one vector per sequence) and the JEPA loss.

    z = mean over real tokens of h            (B, T, D) -> (B, D)
    L = mean over batch and dims of (z_pred - z_target)^2
"""
import torch.nn.functional as F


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


def jepa_loss(pred, target):
    """MSE in embedding space.

    Args:
        pred:   (B, D) predictor output
        target: (B, D) target-encoder embedding (computed under no_grad)

    Returns:
        scalar loss
    """
    return F.mse_loss(pred, target)
