"""Shared building blocks, used by every model (BERT, JEPA, pretrained wrappers).

Modules
-------
attention      : scaled dot-product attention, multi-head attention
blocks         : one transformer encoder block
encoder        : a stack of encoder blocks
inputs         : input adapters (token IDs or continuous features) + positions
pretrained     : pretrained encoder wrapper, pretrained concept-vector input
pooling        : masked mean pooling, (B, T, D) -> (B, D)
embedding_eval : frozen embeddings, collapse stats (std, effective rank), linear probe
checkpoint     : save / reload model, optimizer, epoch, config
"""
