"""Dataset and collate (crop + pad). Generic: used by BERT and JEPA.

Pipeline order:
    raw sequences -> SequenceDataset (one sample, raw length (L,))
                  -> collate_pad    (crop to max_len, pad to batch max -> ids (B, T), pad_mask (B, T))
                  -> model-specific step: bert.masking.mask_tokens  or  jepa.split.collate_jepa

pad_mask convention: 1 = real token, 0 = padding.
"""
import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    """Wraps a list of sequences of token IDs, e.g. [[5, 8, 2], [7, 1, 3, 9, 4], ...]."""

    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        """Returns one raw sequence as a LongTensor of shape (L,). No crop, no padding."""
        return torch.tensor(self.sequences[idx], dtype=torch.long)


def collate_pad(batch, pad_id=0, max_len=None):
    """Turn a list of variable-length sequences into one padded batch.

    Args:
        batch:   list of 1-D LongTensors of different lengths
        pad_id:  ID written at padded positions
        max_len: crop each sequence to its first max_len tokens (None = no crop)

    Returns:
        ids:      (B, T) LongTensor, T = longest sequence after cropping
        pad_mask: (B, T) LongTensor, 1 = real, 0 = padding
    """
    if max_len is not None:
        batch = [seq[:max_len] for seq in batch]                 # crop

    B = len(batch)
    T = max(len(seq) for seq in batch)

    ids = torch.full((B, T), pad_id, dtype=torch.long)           # start as all padding
    pad_mask = torch.zeros((B, T), dtype=torch.long)             # start as all 0 (padding)
    for i, seq in enumerate(batch):
        n = len(seq)
        ids[i, :n] = seq                                          # write real tokens
        pad_mask[i, :n] = 1                                       # mark them as real
    return ids, pad_mask
