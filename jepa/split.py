"""Context / target split for JEPA (temporal: early part -> later part).

    sequence:  [ a  b  c  d | e  f | g  h ]
                 context(k=4)  gap=2  target

context = seq[:k], target = seq[k + gap:], the `gap` tokens in between are dropped.
The gap is given to the predictor, never to the encoder.
"""
from functools import partial

import torch

from data_prepare.dataset import collate_pad


def split_context_target(seq, max_gap=2, generator=None):
    """Split one sequence into an early context and a later target.

    Args:
        seq:       1-D LongTensor or list of IDs, length L >= 2
        max_gap:   largest number of dropped tokens between context and target
        generator: optional torch.Generator (None = new split every call, given = reproducible)

    Returns:
        context: seq[:k]          length k >= 1
        target:  seq[k + gap:]    length L - k - gap >= 1
        gap:     int in [0, max_gap]
    """
    L = len(seq)
    assert L >= 2, "need at least 1 context + 1 target token"
    max_gap = min(max_gap, L - 2)                                   # leave 1 token on each side
    gap = torch.randint(0, max_gap + 1, (1,), generator=generator).item()   # high is exclusive
    k = torch.randint(1, L - gap, (1,), generator=generator).item()        # k in [1, L - gap - 1]
    return seq[:k], seq[k + gap:], gap


def collate_jepa(batch, pad_id=0, max_len=None, max_gap=2, generator=None):
    """Split every sequence of the batch, then pad contexts and targets separately.

    Args:
        batch: list of B 1-D LongTensors of different lengths (from SequenceDataset)

    Returns:
        ctx_ids:  (B, Tc) LongTensor, Tc = longest context in the batch
        ctx_mask: (B, Tc) 1 = real, 0 = padding
        tgt_ids:  (B, Tt) LongTensor, Tt = longest target in the batch
        tgt_mask: (B, Tt)
        gap:      (B,)    LongTensor
    """
    if max_len is not None:
        batch = [seq[:max_len] for seq in batch]                    # crop before splitting
    splits = [split_context_target(seq, max_gap, generator) for seq in batch]
    contexts, targets, gaps = zip(*splits)
    ctx_ids, ctx_mask = collate_pad(list(contexts), pad_id=pad_id)  # (B, Tc), (B, Tc)
    tgt_ids, tgt_mask = collate_pad(list(targets), pad_id=pad_id)   # (B, Tt), (B, Tt)
    gap = torch.tensor(gaps, dtype=torch.long)                      # (B,)
    return ctx_ids, ctx_mask, tgt_ids, tgt_mask, gap
