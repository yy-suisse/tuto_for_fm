"""JEPA-specific parts.

Modules
-------
ema       : frozen target encoder (EMA copy) and its update (step 12)
split     : context / target split with a gap, and the JEPA collate (step 13)
predictor : (z_context, gap) -> predicted z_target (step 13)
loss      : masked mean pooling and the MSE loss in embedding space (step 13)
Coming next: training loop (14), evaluation (15).
"""
