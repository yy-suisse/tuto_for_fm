"""MLM training loop.

Per batch:
    1. corrupt the batch (fresh random mask each time = dynamic masking)
    2. forward -> logits
    3. loss on masked positions
    4. zero_grad -> backward -> clip -> step

Update rule (AdamW adapts the step per weight):  theta <- theta - lr * grad(L)
"""
import torch

from data_prepare.dataset import mask_tokens
from bert.loss import mlm_loss


def train(model, loader, epochs, lr, mask_id, vocab_size, mask_prob=0.15, clip=1.0, optimizer=None):
    """
    Args:
        model:      BertModel (already on its device)
        loader:     DataLoader yielding (ids, pad_mask)
        epochs:     number of passes over the data
        lr:         learning rate (used only when a new optimizer is created)
        mask_id:    ID of the [MASK] token
        vocab_size: vocabulary size
        mask_prob:  masking probability
        clip:       max gradient norm
        optimizer:  None -> create a new AdamW (fresh start)
                    given -> keep using it (resume, or save it afterwards)

    Returns:
        losses: list of float, one per batch
    """
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    device = next(model.parameters()).device     # train where the model lives
    model.train()                                # dropout ON

    losses = []
    for epoch in range(epochs):
        for ids, pad_mask in loader:
            ids, pad_mask = ids.to(device), pad_mask.to(device)

            corrupted, labels = mask_tokens(ids, pad_mask, mask_id, vocab_size, mask_prob)
            logits = model(corrupted, pad_mask)          # (B, T, V)
            loss = mlm_loss(logits, labels)

            optimizer.zero_grad()                        # clear old gradients first
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

            losses.append(loss.item())                   # .item(): plain float, frees the graph
    return losses
