"""JEPA target encoder: frozen copy of the online encoder, updated by exponential moving average.

    theta_target <- m * theta_target + (1 - m) * theta_online       m in [0, 1], ~0.996 -> 1.0

Parameters are averaged; buffers (register_buffer, e.g. fixed positions, BatchNorm stats) are copied.
Every parameter pair has the same shape, e.g. (V, D), (D, D), (D,), so the update is element-wise.
"""
import copy

import torch


def make_target_encoder(encoder):
    """Frozen copy of the encoder: same weights, no gradients, eval mode."""
    target = copy.deepcopy(encoder)    # real copy, not new random weights
    target.requires_grad_(False)       # never trained by the optimizer
    target.eval()                      # dropout OFF -> stable targets
    return target


@torch.no_grad()
def ema_update(target, online, momentum):
    """target <- momentum * target + (1 - momentum) * online, in place."""
    for p_t, p_o in zip(target.parameters(), online.parameters()):
        p_t.mul_(momentum).add_(p_o, alpha=1 - momentum)
    for b_t, b_o in zip(target.buffers(), online.buffers()):
        b_t.copy_(b_o)                 # buffers are copied, not averaged