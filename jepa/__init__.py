"""JEPA-specific parts.

Modules
-------
ema       : frozen target encoder (EMA copy) and its update
split     : context / target split with a gap, and the JEPA collate
predictor : (z_context, gap) -> predicted z_target
loss      : MSE in embedding space
train     : JEPA training loop (momentum schedule, collapse monitor)
Evaluation of the embeddings is model-agnostic: common.embedding_eval.
"""
