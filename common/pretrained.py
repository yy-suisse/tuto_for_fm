"""Plug pretrained parts into the same pipeline.

Encoder interface used by JEPA and by common.embedding_eval:
    model.encode(ids, pad_mask) -> (B, T, D)       model.dim = D

1. PretrainedEncoder   : a whole pretrained transformer (e.g. Hugging Face) as the encoder.
                         ids must come from the pretrained model's OWN tokenizer / vocabulary.
2. ConceptVectorInput  : pretrained vectors per concept (e.g. text embeddings of code labels)
                         as a frozen input table, followed by our own Encoder.
"""
import torch
import torch.nn as nn


class PretrainedEncoder(nn.Module):
    """Wraps a Hugging Face-style encoder: backbone(input_ids, attention_mask).last_hidden_state."""

    def __init__(self, backbone, dim=None, freeze=False):
        """
        Args:
            backbone: pretrained model with .config.hidden_size = D_pre
            dim:      output size D; None -> keep D_pre, else add a Linear D_pre -> D
            freeze:   True -> backbone weights are not trained (only the projection is)
        """
        super().__init__()
        self.backbone = backbone
        d_pre = backbone.config.hidden_size
        self.dim = dim or d_pre
        self.proj = nn.Linear(d_pre, self.dim) if self.dim != d_pre else nn.Identity()
        if freeze:
            self.backbone.requires_grad_(False)

    def encode(self, ids, pad_mask):
        """
        Args:
            ids:      (B, T) token IDs from the backbone's tokenizer
            pad_mask: (B, T) 1 = real, 0 = padding  (= HF attention_mask)

        Returns:
            (B, T, D)
        """
        out = self.backbone(input_ids=ids, attention_mask=pad_mask)
        h = out.last_hidden_state                   # (B, T, D_pre)
        return self.proj(h)                         # (B, T, D)

    def forward(self, ids, pad_mask):
        return self.encode(ids, pad_mask)


class ConceptVectorInput(nn.Module):
    """Input adapter from a pretrained table of concept vectors (drop-in for TokenInput).

        h_t = W E_pre[x_t] + b + P[t]      E_pre: (V, D_pre) frozen, W: (D_pre, D), P: (max_len, D)
    """

    def __init__(self, vectors, dim, max_len, freeze=True):
        """
        Args:
            vectors: (V, D_pre) float tensor, row i = pretrained vector of concept ID i
            dim:     model dimension D
            max_len: longest sequence
            freeze:  True -> the pretrained table is not trained
        """
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        self.tok_emb = nn.Embedding.from_pretrained(vectors, freeze=freeze)   # (V, D_pre)
        self.proj = nn.Linear(vectors.shape[1], dim)                          # D_pre -> D
        self.pos_emb = nn.Embedding(max_len, dim)                             # (max_len, D)

    def forward(self, ids):
        """ids: (B, T) int64 -> (B, T, D)"""
        T = ids.size(1)
        assert T <= self.max_len, f"sequence length {T} > max_len {self.max_len}"
        pos = torch.arange(T, device=ids.device)                 # (T,)
        return self.proj(self.tok_emb(ids)) + self.pos_emb(pos)  # (B, T, D) + (T, D) broadcast
