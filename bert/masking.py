"""BERT input corruption (masked language modeling).

    chosen    = (rand < mask_prob) & (pad_mask == 1)       never mask padding
    corrupted = ids with chosen positions -> mask_id       model input
    labels    = ids at chosen positions, -100 elsewhere    ignored by the loss
"""
import torch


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
    rand = torch.rand(ids.shape, device=ids.device, generator=generator)   # (B, T) uniform [0, 1)
    chosen = (rand < mask_prob) & (pad_mask == 1)                          # (B, T) bool, never padding

    labels = torch.full_like(ids, -100)       # (B, T) nothing to predict by default
    labels[chosen] = ids[chosen]              # predict the original token where masked

    corrupted = ids.clone()                   # (B, T) keep the original ids untouched
    corrupted[chosen] = mask_id
    return corrupted, labels
