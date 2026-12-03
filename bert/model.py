"""BERT = input adapter + encoder + MLM head.

    ids (B, T) -> TokenInput -> (B, T, D) -> Encoder -> (B, T, D) -> MLMHead -> (B, T, V)
"""
import torch.nn as nn

from common.inputs import TokenInput
from common.encoder import Encoder
from bert.heads import MLMHead


class BertModel(nn.Module):
    def __init__(self, vocab_size, dim, max_len, num_heads, ff_dim, num_layers, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.max_len = max_len

        self.embed = TokenInput(vocab_size, dim, max_len)
        self.enc = Encoder(dim, num_heads, ff_dim, num_layers, dropout)
        self.head = MLMHead(dim, vocab_size)

    def encode(self, ids, pad_mask):
        """Hidden states only (used later for probing / JEPA): (B, T) -> (B, T, D)"""
        return self.enc(self.embed(ids), pad_mask)

    def forward(self, ids, pad_mask):
        """
        Args:
            ids:      (B, T) token IDs (already corrupted during training)
            pad_mask: (B, T) 1 = real, 0 = padding; used by attention

        Returns:
            logits: (B, T, V)
        """
        return self.head(self.encode(ids, pad_mask))
