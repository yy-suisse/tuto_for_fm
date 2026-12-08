"""Evaluation of frozen sequence embeddings. Model-agnostic: BERT-only, BERT + JEPA, pretrained wrapper.

A training loss alone does not say if embeddings are useful (the JEPA loss can drop while the
model collapses), so check the embeddings Z (N, D) directly:

    std per dimension : std over patients of each dim       -> ~0  = full collapse
    effective rank    : erank = exp(-sum_i p_i log p_i),       -> << D = dimensional collapse
                        p_i = s_i / sum_j s_j, s = singular values of centered Z
    linear probe      : nn.Linear(D, C) trained on frozen Z  -> ~chance = label not readable
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.pooling import masked_mean_pool


@torch.no_grad()
def embed(model, loader):
    """One vector per sequence from a frozen encoder.

    Args:
        model:  any encoder with .encode(ids, pad_mask) -> (B, T, D)  (BertModel, PretrainedEncoder)
        loader: DataLoader yielding (ids, pad_mask), shuffle=False so rows keep the label order

    Returns:
        Z: (N, D) on CPU, N = number of sequences
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()                                                  # dropout OFF

    Z = []
    for ids, pad_mask in loader:
        ids, pad_mask = ids.to(device), pad_mask.to(device)       # (B, T), (B, T)
        h = model.encode(ids, pad_mask)                           # (B, T, D)
        Z.append(masked_mean_pool(h, pad_mask).cpu())             # (B, D)

    model.train(was_training)                                     # restore previous mode
    return torch.cat(Z)                                           # (N, D)


def collapse_stats(Z):
    """
    Args:
        Z: (N, D) embeddings

    Returns:
        dict: std_mean, std_min (over dims), erank in [1, min(N, D)]
    """
    std = Z.std(dim=0)                                            # (D,) spread of each dim
    Zc = Z - Z.mean(dim=0)                                        # (N, D) centered
    s = torch.linalg.svdvals(Zc)                                  # (min(N, D),) singular values
    p = s / s.sum()                                               # share of spread per direction
    erank = torch.exp(-(p * torch.log(p + 1e-12)).sum())          # 1e-12: avoids log(0)
    return {"std_mean": std.mean().item(), "std_min": std.min().item(), "erank": erank.item()}


def linear_probe(Z_train, y_train, Z_val, y_val, n_classes, epochs=200, lr=1e-2):
    """Train only a linear layer on frozen embeddings; report validation accuracy.

    Args:
        Z_train: (N_train, D), y_train: (N_train,) long
        Z_val:   (N_val, D),   y_val:   (N_val,)   long
        n_classes: C

    Returns:
        val accuracy (float)
    """
    mean, std = Z_train.mean(0), Z_train.std(0) + 1e-6           # (D,), train statistics only
    Z_train = (Z_train - mean) / std                              # (N_train, D)
    Z_val = (Z_val - mean) / std                                  # (N_val, D), same numbers

    probe = nn.Linear(Z_train.shape[1], n_classes)                # D -> C
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr)
    for _ in range(epochs):                                       # full batch: N is small
        loss = F.cross_entropy(probe(Z_train), y_train)           # (N_train, C) vs (N_train,)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        pred = probe(Z_val).argmax(-1)                            # (N_val,)
    return (pred == y_val).float().mean().item()
