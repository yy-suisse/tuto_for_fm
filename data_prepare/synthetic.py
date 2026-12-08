"""Synthetic sequences for testing the pipeline without real data.

ID convention: 0 = padding, 1..98 = tokens, 99 = [MASK]  (vocabulary V = 100).
"""
import torch


def random_sequences(n, min_len=3, max_len=8, low=1, high=99, generator=None):
    """n sequences of random token IDs in [low, high), lengths in [min_len, max_len].

    Returns:
        list of n lists of ints (variable lengths)
    """
    seqs = []
    for _ in range(n):
        L = int(torch.randint(min_len, max_len + 1, (1,), generator=generator))
        seqs.append(torch.randint(low, high, (L,), generator=generator).tolist())   # (L,) -> list
    return seqs


def labeled_sequences(n, min_len=3, max_len=8, generator=None):
    """Two classes that use different tokens: class 0 -> IDs 1..49, class 1 -> IDs 50..98.

    Returns:
        seqs:   list of n lists of ints
        labels: (n,) LongTensor, 0 or 1
    """
    labels = torch.randint(0, 2, (n,), generator=generator)                       # (n,)
    seqs = []
    for y in labels.tolist():
        low, high = (1, 50) if y == 0 else (50, 99)
        seqs += random_sequences(1, min_len, max_len, low, high, generator)
    return seqs, labels
