"""Masked language modeling loss.

    L = -(1/|M|) * sum_{t in M} log p(x_t | x_corrupted)

M = masked positions (labels != -100). Other positions are ignored.
"""
import torch.nn.functional as F


def mlm_loss(logits, labels):
    """
    Args:
        logits: (B, T, V) raw scores from the head
        labels: (B, T) original ID at masked positions, -100 elsewhere

    Returns:
        scalar loss (mean over masked positions)
    """
    if (labels != -100).sum() == 0:
        # no masked token in this batch: cross-entropy would be NaN (0/0).
        # Return a zero that keeps the graph, so backward() still works.
        return logits.sum() * 0.0

    V = logits.size(-1)
    return F.cross_entropy(
        logits.view(-1, V),      # (B*T, V)
        labels.view(-1),         # (B*T,)
        ignore_index=-100,
    )
