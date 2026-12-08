"""JEPA training loop.

Per batch:
    1. z_c    = pool(online.encode(ctx))       (B, D)  with gradients
    2. z_t    = pool(target.encode(tgt))       (B, D)  under no_grad (stop-gradient)
    3. z_pred = predictor(z_c, gap)            (B, D)
    4. loss   = MSE(z_pred, z_t)
    5. zero_grad -> backward -> clip -> step   updates online + predictor
    6. ema_update(target, online, m_s)         updates target, AFTER step

Momentum schedule:  m_s = m0 + (1 - m0) * s / S     (s = step, S = epochs * len(loader))
Collapse monitor:   std_z = mean over D of (std over B of z_t)   -> must stay > 0
"""
import torch

from jepa.ema import ema_update
from common.pooling import masked_mean_pool
from jepa.loss import jepa_loss


def train_jepa(online, target, predictor, loader, epochs, lr,
               m0=0.996, clip=1.0, optimizer=None):
    """
    Args:
        online:    BertModel (on its device), only .encode() is used
        target:    make_target_encoder(online), frozen, stays in eval()
        predictor: Predictor (same device as online)
        loader:    DataLoader with collate_fn=collate_jepa
                   -> ctx_ids (B, Tc), ctx_mask (B, Tc), tgt_ids (B, Tt), tgt_mask (B, Tt), gap (B,)
        epochs:    number of passes over the data
        lr:        learning rate (used only when a new optimizer is created)
        m0:        starting EMA momentum, goes linearly to 1.0
        clip:      max gradient norm (online + predictor together)
        optimizer: None -> new AdamW over online + predictor; given -> keep using it

    Returns:
        losses: list of float, one per batch
        stds:   list of float, std_z per batch (collapse monitor)
    """
    params = list(online.parameters()) + list(predictor.parameters())   # trained by gradients
    if optimizer is None:
        optimizer = torch.optim.AdamW(params, lr=lr)
    device = next(online.parameters()).device    # train where the model lives
    online.train()                               # dropout ON
    predictor.train()                            # target is never set to train()

    total_steps = epochs * len(loader)           # S
    s = 0                                        # step counter, keeps counting across epochs
    losses, stds = [], []
    for epoch in range(epochs):
        for ctx_ids, ctx_mask, tgt_ids, tgt_mask, gap in loader:
            ctx_ids, ctx_mask = ctx_ids.to(device), ctx_mask.to(device)   # (B, Tc), (B, Tc)
            tgt_ids, tgt_mask = tgt_ids.to(device), tgt_mask.to(device)   # (B, Tt), (B, Tt)
            gap = gap.to(device)                                          # (B,)

            z_c = masked_mean_pool(online.encode(ctx_ids, ctx_mask), ctx_mask)      # (B, Tc, D) -> (B, D)
            with torch.no_grad():
                z_t = masked_mean_pool(target.encode(tgt_ids, tgt_mask), tgt_mask)  # (B, Tt, D) -> (B, D)
            z_pred = predictor(z_c, gap)                                            # (B, D)
            loss = jepa_loss(z_pred, z_t)                                           # scalar

            optimizer.zero_grad()                        # clear old gradients first
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip) # both modules
            optimizer.step()

            m = m0 + (1 - m0) * s / total_steps          # m0 -> 1
            ema_update(target, online, m)                # AFTER the optimizer step
            s += 1

            losses.append(loss.item())                   # .item(): plain float, frees the graph
            stds.append(z_t.std(dim=0).mean().item())    # (B, D) -> (D,) -> scalar
    return losses, stds
