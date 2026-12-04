"""Shared building blocks used by every model (BERT, JEPA, ...).

Modules
-------
attention : scaled dot-product attention, multi-head attention
blocks    : one transformer encoder block
encoder   : a stack of encoder blocks
inputs    : input adapters (token IDs or continuous features) + positions
checkpoint: save / reload model, optimizer, epoch, config
"""
