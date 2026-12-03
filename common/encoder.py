"""Stack of encoder blocks.

Encoder contract (any encoder, ours or a pretrained wrapper, must follow it):
    input : x (B, T, D_in), mask (B, T) or None
    output: hidden states (B, T, D)
    attribute: self.dim = D
"""
import torch.nn as nn

from common.blocks import EncoderBlock


class Encoder(nn.Module):
    def __init__(self, dim, num_heads, ff_dim, num_layers, dropout=0.1):
        super().__init__()
        self.dim = dim   # output size, read by heads and by JEPA
        # nn.ModuleList (not a Python list) so weights are registered:
        # .to(device), .train()/.eval() and the optimizer all see them
        self.layers = nn.ModuleList(
            [EncoderBlock(dim, num_heads, ff_dim, dropout) for _ in range(num_layers)]
        )

    def forward(self, x, mask=None):
        """x: (B, T, D), mask: (B, T) -> (B, T, D)"""
        for layer in self.layers:
            x = layer(x, mask)    # output of one block is the input of the next
        return x
