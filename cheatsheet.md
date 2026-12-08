# Cheat sheet

Shape convention: `B` batch, `T` length, `D` model dim, `H` heads, `dh = D/H` head dim, `FF` feed-forward size, `V` vocabulary.

---

## Attention

### Why `softmax(scores, dim=-1)` for scores of shape `(B, T, T)`?

- `scores[b, i, j]` = how well **query `i`** matches **key `j`**. The last dim (`-1`) runs over keys.
- Output of item `i` is a weighted average of values: $\text{out}_i = \sum_j w_{ij}\, v_j$. The sum is over `j`, so the weights must be normalized over `j`.
- In `weights @ v` = `(B, T, T) @ (B, T, d)`, the last dim of `weights` (keys) meets the `T` dim of `v`.

Example, query 0:

```
scores[0, 0, :] = [2.0, 0.0, 1.0]
softmax(dim=-1) → [0.67, 0.09, 0.24]      # sums to 1
out_0 = 0.67·v_0 + 0.09·v_1 + 0.24·v_2    # weighted average
```

Pitfall: `dim=1` (= `-2`) normalizes each **column** (each key across queries). Rows no longer sum to 1, so `out_i` is not an average and padding masks lose their meaning.

Check:

```python
weights = torch.softmax(scores, dim=-1)
assert torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1)))
```

### Is it a convention that dim `-2` = query and dim `-1` = key?

Yes, and it follows from the order of the matrix product:

$$\text{scores} = Q K^\top: \quad (T_q, d) \;@\; (d, T_k) \;\rightarrow\; (T_q, T_k)$$

- Rows come from the first operand (`q`) → dim `-2` = queries.
- Columns come from the second operand (`k`) → dim `-1` = keys.
- `(B, T, T)`: dim 1 = query, dim 2 = key. `(B, H, T, T)`: dims 2 and 3. Always read as `-2` query, `-1` key.

| Tensor | Shape | Axis meaning |
|---|---|---|
| `scores`, `weights` | `(B, H, T_q, T_k)` | row = query, column = key |
| padding mask | `(B, 1, 1, T_k)` | hides **keys**; the `1`s broadcast over heads and queries |
| `out = weights @ v` | `(B, H, T_q, dh)` | one output per query |

Notes:
- Writing `k @ q.T` instead transposes everything: you would need `softmax(dim=-2)` and `weights.T @ v`. Same math, harder to read. Papers and `F.scaled_dot_product_attention` all use `Q Kᵀ`.
- In cross-attention, queries and keys come from different sequences, so `T_q ≠ T_k`: scores are `(B, T_q, T_k)`.

### Attention mask shape

- `(B, 1, T)` with single-head attention, `(B, 1, 1, T)` with multi-head attention.
- `1` = real token, `0` = padding.

---

## Data and MLM masking

### Data pipeline, step by step

Example: 3 sequences, `max_len = 5`, `pad_id = 0`, `mask_id = 99`, `batch_size = 3`.

```
raw sequences → SequenceDataset → DataLoader → collate_pad → mask_tokens → model → loss
```

**1. Raw data**: Python list of lists of token IDs, any length.

```python
sequences = [[5, 8, 2], [7, 1, 3, 9, 4, 6], [6, 2, 8, 1]]   # lengths 3, 6, 4
```

**2. `SequenceDataset[i]`**: one sample as a 1-D LongTensor, raw length (no crop, no pad).

```
ds[1] = tensor([7, 1, 3, 9, 4, 6])     shape (6,)
```

**3. DataLoader groups samples**: a Python list of `batch_size` tensors of different lengths, passed to `collate_fn`.

```
batch = [tensor([5, 8, 2]), tensor([7, 1, 3, 9, 4, 6]), tensor([6, 2, 8, 1])]
shapes: (3,), (6,), (4,)
```

**4a. `collate_pad`: crop** each sequence to `max_len`.

```
[5, 8, 2]   [7, 1, 3, 9, 4]   [6, 2, 8, 1]      (the 6 is dropped)
```

**4b. `collate_pad`: pad** to the longest remaining length `T = 5`, and build `pad_mask`.

```
ids (B, T) = (3, 5)          pad_mask (3, 5)
[[5, 8, 2, 0, 0],            [[1, 1, 1, 0, 0],
 [7, 1, 3, 9, 4],             [1, 1, 1, 1, 1],
 [6, 2, 8, 1, 0]]             [1, 1, 1, 1, 0]]
```

**5. `mask_tokens`**: choose real tokens with probability `mask_prob`, replace them by `mask_id`, build `labels`.

```
chosen masked tokens(3, 5)          corrupted (3, 5)                labels (3, 5)
bool:prob & non-padded      replace masked token id to mask_id      put all non-masked to -100, not for loss computation
[[F, T, F, F, F],                  [[5, 99, 2, 0, 0],               [[-100,    8, -100, -100, -100],
 [F, F, F, T, F],                   [7, 1, 3, 99, 4],                [-100, -100, -100,    9, -100],
 [T, F, F, F, F]]                   [99, 2, 8, 1, 0]]                [  6, -100, -100, -100, -100]]
```

**6. Model**: `model(corrupted, pad_mask)`.

```
corrupted (3, 5) → TokenInput (3, 5, D) → Encoder (3, 5, D) → MLMHead logits (3, 5, V)
```

**7. Loss**: `mlm_loss(logits, labels)` flattens to `(15, V)` and `(15,)`, keeps the 3 positions with a label ≠ `-100`, returns one scalar.

| Step | Object | Type | Shape |
|---|---|---|---|
| 1 | `sequences` | list of lists | — |
| 2 | `ds[i]` | LongTensor | `(L_i,)` |
| 3 | `batch` | list of LongTensors | `B` × `(L_i,)` |
| 4 | `ids`, `pad_mask` | LongTensor | `(B, T)`, `T = min(max L_i, max_len)` |
| 5 | `corrupted`, `labels` | LongTensor | `(B, T)` |
| 6 | `logits` | FloatTensor | `(B, T, V)` |
| 7 | `loss` | FloatTensor | `()` scalar |

Notes:
- `T` changes from batch to batch: it is the longest sequence **in this batch** after cropping.
- `mask_tokens` runs inside the training loop, so the same sequence gets a new random mask each epoch (dynamic masking).

### DataLoader + `collate_fn`: what the loader returns

The loader yields the output of `collate_fn`, not of `__getitem__`. `__getitem__` is still called, but its outputs go into `collate_fn` first.

```
for ids, pad_mask in loader:
  1. pick B indices                   [4, 0, 7]
  2. __getitem__ for each             [ds[4], ds[0], ds[7]]    list of 1-D tensors
  3. collate_fn(list)                 collate_pad(...) → (ids, pad_mask)
  4. yield the result                 ids (B, T), pad_mask (B, T)
```

- `__getitem__` = one sample. `collate_fn` = how samples become a batch.
- Without `collate_fn`, `default_collate` uses `torch.stack` → fails on sequences of different lengths.
- `collate_fn` receives only the list, so fix extra arguments with `partial`:

```python
from functools import partial
loader = DataLoader(ds, batch_size=8, shuffle=True,
                    collate_fn=partial(collate_pad, pad_id=0, max_len=128))
```

- Prefer `partial` over `lambda` on Windows: with `num_workers > 0`, workers pickle the function, and a lambda cannot be pickled.

### `pad_mask` vs MLM mask: two different things

`pad_mask = 1` only means "real token, not padding". It says nothing about MLM: a real token can still be hidden by `mask_id`.

| Tensor | Question it answers | Used by |
|---|---|---|
| `pad_mask` | real token (`1`) or padding (`0`)? | attention: padding gets weight 0 |
| `chosen` / `labels != -100` | was this real token hidden for MLM? | `mask_tokens` (input) and the loss |

Example (`mask_id = 99`, `pad_id = 0`):

```
ids        : [ 7,  1,  3,  9,  0 ]
pad_mask   : [ 1,  1,  1,  1,  0 ]       4 real tokens, 1 padding
chosen     : [ F,  T,  F,  F,  F ]       MLM hides position 1 (never padding)
corrupted  : [ 7, 99,  3,  9,  0 ]       model input
labels     : [-100, 1, -100, -100, -100]
```

- Visible to the model: `pad_mask == 1` and not chosen → positions 0, 2, 3.
- Hidden, to predict: chosen → position 1. Its `pad_mask` stays `1`: the `[MASK]` position is real, and attention must use it because the prediction is made there.
- Padding: `pad_mask == 0` → position 4. Ignored by attention, never chosen.

```python
chosen = (torch.rand(ids.shape) < mask_prob) & (pad_mask == 1)
```

### MLM labels: `-100` everywhere except hidden positions

- Hidden (MLM-masked) position → original token ID.
- Every other position → `-100`: visible real tokens **and** padding.

```
corrupted : [ 7,   99,   3,    9,    0  ]
labels    : [-100,  1,  -100, -100, -100]
             visible hidden visible visible padding
```

```python
labels = torch.full_like(ids, -100)
labels[chosen] = ids[chosen]
loss = F.cross_entropy(logits.view(-1, V), labels.view(-1), ignore_index=-100)
```

- `ignore_index=-100` drops those positions; the loss is the mean over hidden positions only.
- `-100` is PyTorch's default `ignore_index`. Any value that is never a real token ID works; `0` does not (it can be a token or the padding ID).
- Visible tokens are not predicted: the model already sees them, so it would only learn to copy.

---

## Training

### Training loop skeleton (one step = one batch)

Masking is inside the **batch** loop, so each sequence gets a new random mask every epoch (dynamic masking).

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
model.train()                                      # dropout ON

for epoch in range(epochs):                        # pass over the whole dataset
    for ids, pad_mask in loader:                   # one batch = one training step
        # 0. move to device
        ids, pad_mask = ids.to(device), pad_mask.to(device)

        # 1. corrupt (new random mask every step)
        corrupted, labels = mask_tokens(ids, pad_mask, mask_id, vocab_size)

        # 2. forward
        logits = model(corrupted, pad_mask)        # (B, T, V)

        # 3. loss
        loss = mlm_loss(logits, labels)            # scalar

        # 4. update
        optimizer.zero_grad()                      # clear old gradients
        loss.backward()                            # compute new gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()                           # θ ← θ − lr · ∇L
```

- 1 epoch = `len(loader)` steps.
- Order in step 4 matters: `zero_grad` → `backward` → `clip` → `step`. Without `zero_grad`, gradients add up across steps.
- Log with `loss.item()` (plain float), not `loss` (keeps the graph in memory).

---

## Evaluation

### Evaluate on held-out data (`bert/evaluate.py`)

- Split once: e.g. 80% train / 20% validation. Never train on validation.
- Two metrics, over masked positions only:
  - **loss**: same cross-entropy as training
  - **accuracy**: $\text{acc} = \frac{1}{|M|}\sum_{t \in M} \mathbb{1}[\arg\max_v \text{logits}_{t,v} = x_t]$, $M$ = masked positions of the whole validation set
- Random model: loss ≈ `ln(V)`, accuracy ≈ `1/V`.

```python
@torch.no_grad()                      # no graph, no gradients
def evaluate(model, loader, mask_id, vocab_size, mask_prob=0.15, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)   # fixed masks
    model.eval()                                            # dropout OFF
    loss_sum, n_correct, n_masked = 0.0, 0, 0
    for ids, pad_mask in loader:
        corrupted, labels = mask_tokens(ids, pad_mask, mask_id, vocab_size, mask_prob, generator=g)
        logits = model(corrupted, pad_mask)
        valid = labels != -100
        n = valid.sum().item()
        loss_sum  += mlm_loss(logits, labels).item() * n            # batch mean × count
        n_correct += ((logits.argmax(-1) == labels) & valid).sum().item()
        n_masked  += n
    model.train()                                           # back to training mode
    return {"loss": loss_sum / n_masked, "acc": n_correct / n_masked}
```

| Training | Evaluation |
|---|---|
| `model.train()` (dropout ON) | `model.eval()` (dropout OFF) |
| gradients + optimizer | `torch.no_grad()`, no optimizer |
| new random masks every step | fixed masks (seeded generator) |
| `shuffle=True` | `shuffle=False` |

Pitfalls:
- **Average over tokens, not batches.** Each batch loss is already a mean over its own masked tokens, and batches have different counts. Weight by `n`, divide by the total.
- **Restore `model.train()`** after evaluating, or training continues without dropout.
- Use the batch's own `pad_mask`, not a variable left over from another cell.

### Same validation masks at every evaluation: `torch.Generator`

`torch.rand` has no `seed` argument; pass a generator that holds the seed.

```python
g = torch.Generator(device=device).manual_seed(0)       # once per evaluate call
rand = torch.rand(ids.shape, device=ids.device, generator=g)
```

- Create it **once per evaluate call**, not per batch: each batch gets a different mask, but the whole sequence of masks repeats at every call.
- Do **not** use `torch.manual_seed(...)` here: it resets the global random state, so training masks and dropout would repeat too.
- Training calls `mask_tokens(..., generator=None)` → fresh random masks every step.
- Generator and tensor must be on the same device (`"cuda"` generator for GPU tensors).

### Reading train vs validation curves

| Train loss | Val loss | Meaning |
|---|---|---|
| ↓ | ↓ | learning something that generalizes |
| ↓ | flat or ↑ | **overfitting**: memorizing the training set |
| flat | flat | not learning (lr, bug, too small model) |

- Small validation set → noisy numbers. With ~20 masked tokens, accuracy moves in steps of ~5% (1 correct guess = 1/20).

---

## Checkpoints

### Save and reload (`common/checkpoint.py`)

| Key | Content | Needed to |
|---|---|---|
| `"model"` | `model.state_dict()`: name → weight tensor | reuse the model |
| `"optimizer"` | `optimizer.state_dict()`: AdamW running averages | resume training smoothly |
| `"epoch"` | last finished epoch | continue the epoch count |
| `"config"` | constructor arguments (plain dict) | rebuild the same architecture |

```python
# save
config = dict(vocab_size=V, dim=32, max_len=MAX_LEN, num_heads=4, ff_dim=64, num_layers=2)
model = BertModel(**config).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)   # outside train(), so it can be saved
train(model, loader, ..., optimizer=optimizer)
save_checkpoint("checkpoints/bert.pt", model, optimizer, epoch=20, config=config)

# reload: config -> model -> .to(device) -> optimizer -> load
cfg = read_config("checkpoints/bert.pt")
model = BertModel(**cfg).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
ckpt = load_checkpoint("checkpoints/bert.pt", model, optimizer, map_location=device)
```

- `state_dict` keys come from attribute names: `embed.tok_emb.weight`, `enc.layers.0.attn.q_proj.weight`, `head.proj.bias`. Renaming an attribute breaks old checkpoints.
- Check a reload: evaluate before saving and after loading with the same `seed` → identical numbers.

Pitfalls:
- `model.load_state_dict(...)` works **in place** and returns a key report. Never write `model = model.load_state_dict(...)`.
- Save `optimizer.state_dict()`, not the optimizer object. Save `model.state_dict()`, not `torch.save(model)` (that ties the file to your class code).
- Create the optimizer **after** `model.to(device)`, so its state sits on the same device as the weights.
- `map_location="cpu"` loads a GPU checkpoint on any machine; move the model to the device afterwards.
- `os.makedirs(os.path.dirname(path))` fails when the path has no folder (`"bert.pt"` → `""`): check the folder first.

### Resuming training: pass the optimizer into `train()`

```python
def train(model, loader, epochs, lr, ..., optimizer=None):
    if optimizer is None:                          # fresh start
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    ...                                            # given: keep its state (resume)
```

- `optimizer=None` → new AdamW. Given → continues with its saved running averages.
- When an optimizer is passed, `lr` is ignored: the optimizer already has its own.
- Resume: `train(model, loader, epochs=5, ..., optimizer=optimizer)`, then save with `epoch=ckpt["epoch"] + 5`.

---

## JEPA

### Target encoder = EMA copy (`jepa/ema.py`)

| | Online (context) encoder | Target encoder |
|---|---|---|
| Sees | context part of the sequence | target part |
| Updated by | gradients (optimizer) | EMA of the online encoder, **no gradients** |
| Role | the encoder you keep | gives stable targets to predict |

Update after every optimizer step: `θ_target ← m · θ_target + (1 − m) · θ_online`
- `m` = momentum, usually 0.996 → 1.0 over training. Higher `m` = slower, more stable target.
- Memory of about `1 / (1 − m)` steps: `m = 0.996` → target ≈ online averaged over the last ~250 steps.
- Example: `m = 0.99`, target weight 1.0, online weight 2.0 → `0.99·1.0 + 0.01·2.0 = 1.01`.

```python
def make_target_encoder(encoder):
    target = copy.deepcopy(encoder)    # real copy (a new model would have random weights)
    target.requires_grad_(False)       # never trained by the optimizer
    target.eval()                      # dropout OFF -> stable targets
    return target

@torch.no_grad()
def ema_update(target, online, momentum):
    for p_t, p_o in zip(target.parameters(), online.parameters()):
        p_t.mul_(momentum).add_(p_o, alpha=1 - momentum)   # in place
    for b_t, b_o in zip(target.buffers(), online.buffers()):
        b_t.copy_(b_o)                                     # buffers copied, not averaged
```

Pitfalls:
- `p_t = m * p_t + ...` only rebinds a local name; the model is unchanged. Use in-place `mul_` / `add_`.
- Never put the target's parameters in the optimizer.
- `parent.train()` also switches every child module back to training mode. Keep the target as its own variable, not as an attribute of the online model.
- Check with `p.clone()`: without it, the "before" copy is the same tensor that `ema_update` changes, so the check always passes.

### Target outputs: always under `torch.no_grad()`

```python
with torch.no_grad():
    z_target = target(target_ids, target_pad_mask)     # fixed goal, no gradient
```

- With frozen weights and integer inputs, there is already no graph. Still write it:
  1. it is the **stop-gradient** that prevents collapse (every patient → same vector, loss 0);
  2. it stays correct if the target ever shares weights with the online encoder (e.g. `m = 0`, shared embedding table);
  3. it saves memory when something does require grad.
- Equivalent: `.detach()` on the output.

### Predictor and loss (`jepa/split.py`, `jepa/predictor.py`, `jepa/loss.py`)

Temporal split: context = early part, target = later part, `gap` tokens dropped in between.

```
[ a  b  c  d | e  f | g  h ]
  context(k=4)  gap=2  target        k in [1, L - gap - 1], gap in [0, min(max_gap, L - 2)]
```

| Quantity | Formula | Shape |
|---|---|---|
| context embedding | `z_c = pool(E_online(context))` | `(B, D)` |
| target embedding | `z_t = pool(E_target(target))`, under `no_grad` | `(B, D)` |
| prediction | `ẑ_t = FFN(z_c + gap_emb(gap))` | `(B, D)` |
| loss | `mean((ẑ_t − z_t)²)` | scalar |

```python
def masked_mean_pool(h, pad_mask):                  # (B, T, D), (B, T) -> (B, D)
    mask = pad_mask.unsqueeze(-1).float()           # (B, T, 1)
    return (h * mask).sum(1) / mask.sum(1).clamp(min=1)
```

- **Why a predictor?** With `‖z_c − z_t‖²`, the encoder must give the early and late parts the same vector, so it erases what changes over time (the progression) and can collapse to a constant. The predictor learns the change; the encoder only has to make `z_c` informative enough to predict `z_t`.
- **The gap goes into the predictor, not the encoder:** `z_c` stays a summary of the past, and the encoder never sees the target date (no leakage).
- `torch.randint(low, high, ...)`: `high` is **exclusive**. Gap in `[0, max_gap]` → `torch.randint(0, max_gap + 1, (1,))`.
- `nn.Module.__init__` must call `super().__init__()` first, or layers are not registered.
- `self.gap_emb(gap)` calls the layer on the input; `self.gap_emb + z_c` adds a module (error).
- Gradient check after `loss.backward()`: online encoder and predictor have `.grad`, target has none, `z_t.requires_grad == False`.
