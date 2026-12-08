"""JEPA loss: MSE in embedding space.

    L = mean over batch and dims of (z_pred - z_target)^2
"""
import torch.nn.functional as F


def jepa_loss(pred, target):
    """
    Args:
        pred:   (B, D) predictor output
        target: (B, D) target-encoder embedding (computed under no_grad)

    Returns:
        scalar loss
    """
    return F.mse_loss(pred, target)
