"""Dataset, collate (crop + pad) and BERT masking.

Pipeline order:
    raw sequences -> SequenceDataset (one sample, raw length)
                  -> collate_pad    (crop to max_len, pad to batch max, pad_mask)
                  -> mask_tokens    (corrupt input, build labels)

pad_mask convention: 1 = real token, 0 = padding.
labels convention:   original token ID at masked positions, -100 elsewhere (ignored by the loss).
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


def mask_tokens(ids, pad_mask, mask_id, vocab_size, mask_prob=0.15, generator=None):
    """Corrupt a padded batch for masked language modeling.

    Args:
        ids:        (B, T) original token IDs
        pad_mask:   (B, T) 1 = real, 0 = padding
        mask_id:    ID of the [MASK] token
        vocab_size: vocabulary size (kept for the later 80/10/10 refinement)
        mask_prob:  probability of choosing each real token
        generator:  optional torch.Generator (same device as ids).
                    None  -> global random state, new masks every call (training)
                    given -> reproducible masks from its seed (evaluation)

    Returns:
        corrupted: (B, T) input with chosen positions replaced by mask_id
        labels:    (B, T) original ID at chosen positions, -100 elsewhere
    """
    # Boolean (B, T): random draw below mask_prob AND a real token (never padding)
    rand = torch.rand(ids.shape, device=ids.device, generator=generator)
    chosen = (rand < mask_prob) & (pad_mask == 1)

    labels = torch.full_like(ids, -100)       # nothing to predict by default
    labels[chosen] = ids[chosen]              # predict the original token where masked

    corrupted = ids.clone()                   # keep the original ids untouched
    corrupted[chosen] = mask_id
    return corrupted, labels
