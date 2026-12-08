"""BERT-specific parts.

Modules
-------
masking  : MLM corruption (mask_tokens)
heads    : MLM head, (B, T, D) -> (B, T, V)
loss     : MLM loss over masked positions
model    : BertModel = TokenInput + Encoder + MLMHead
train    : MLM training loop
evaluate : held-out MLM loss and accuracy with fixed masks
"""
