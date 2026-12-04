"""MLM evaluation on held-out data.

Metrics, over masked positions M of the whole validation set:
    loss = -(1/|M|) * sum_{t in M} log p(x_t | x_corrupted)
    acc  =  (1/|M|) * sum_{t in M} 1[argmax_v logits_{t,v} == x_t]

Rules:
    - model.eval()      : dropout OFF
    - torch.no_grad()   : no graph, no gradients, no optimizer
    - average over masked tokens, not over batches (batches have different counts)
    - fixed seed        : same masks at every evaluation -> fair before/after comparison
"""
import torch

from data_prepare.dataset import mask_tokens
from bert.loss import mlm_loss


@torch.no_grad()                                   # applies to the whole function
def evaluate(model, loader, mask_id, vocab_size, mask_prob=0.15, seed=0):
    """
    Args:
        model:      BertModel
        loader:     DataLoader over the validation set (use shuffle=False)
        mask_id:    ID of the [MASK] token
        vocab_size: vocabulary size
        mask_prob:  masking probability
        seed:       seed of the masking generator (same seed -> same masks)

    Returns:
        {"loss": float, "acc": float}
    """
    device = next(model.parameters()).device
    # local generator: reproducible masks without touching the global random state
    # (torch.manual_seed would also reset training masks and dropout)
    g = torch.Generator(device=device).manual_seed(seed)   # once per call, not per batch

    was_training = model.training
    model.eval()                                   # dropout OFF

    loss_sum, n_correct, n_masked = 0.0, 0, 0
    for ids, pad_mask in loader:
        ids, pad_mask = ids.to(device), pad_mask.to(device)

        corrupted, labels = mask_tokens(ids, pad_mask, mask_id, vocab_size, mask_prob, generator=g)
        logits = model(corrupted, pad_mask)        # (B, T, V)

        valid = labels != -100                     # masked positions only
        n = valid.sum().item()

        loss_sum += mlm_loss(logits, labels).item() * n               # batch mean × count
        n_correct += ((logits.argmax(-1) == labels) & valid).sum().item()
        n_masked += n

    model.train(was_training)                      # restore the previous mode
    if n_masked == 0:
        return {"loss": float("nan"), "acc": float("nan")}
    return {"loss": loss_sum / n_masked, "acc": n_correct / n_masked}
