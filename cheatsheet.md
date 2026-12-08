# Cheat sheet: BERT and JEPA from scratch

Shapes: `B` batch, `T` length, `D` model dim, `H` heads, `dh = D/H`, `FF` feed-forward size, `V` vocabulary, `N` number of sequences, `C` classes.
IDs: `0` = padding, `1..98` = tokens, `99` = `[MASK]`.

## 0. Repo map

| Folder | Module | Content |
|---|---|---|
| `common/` | `attention` | scaled dot-product attention, multi-head attention |
| | `blocks`, `encoder` | encoder block, stack of blocks: `(B, T, D) → (B, T, D)` |
| | `inputs` | `TokenInput` (IDs), `FeatureInput` (continuous) + positions → `(B, T, D)` |
| | `pretrained` | `PretrainedEncoder` (HF model), `ConceptVectorInput` (pretrained concept vectors) |
| | `pooling` | `masked_mean_pool`: `(B, T, D) → (B, D)` |
| | `embedding_eval` | `embed`, `collapse_stats`, `linear_probe` on frozen embeddings |
| | `checkpoint` | save / reload model, optimizer, epoch, config |
| `data_prepare/` | `dataset` | `SequenceDataset`, `collate_pad` → `ids, pad_mask (B, T)` |
| | `synthetic` | random and labeled synthetic sequences |
| `bert/` | `masking`, `heads`, `loss`, `model`, `train`, `evaluate` | MLM: corrupt → encode → `(B, T, V)` → loss |
| `jepa/` | `ema`, `split`, `predictor`, `loss`, `train` | target EMA copy, context/target split, predictor, MSE, loop |
| `scripts/` | `run_pipeline.py` | end-to-end: data → BERT → JEPA from BERT → evaluation |

Rule: `common/` and `data_prepare/` are shared; `bert/` and `jepa/` hold only model-specific code.
Run everything: `pip install -e .`, then `python scripts/run_pipeline.py` from the repo root.

---

## 1. Attention

`Attention(Q, K, V) = softmax(Q Kᵀ / √dh + mask) V`

| Tensor | Shape | Meaning |
|---|---|---|
| `scores`, `weights` | `(B, H, T_q, T_k)` | row = query (dim `-2`), column = key (dim `-1`) |
| padding mask | `(B, 1, 1, T_k)` | hides **keys**; broadcasts over heads and queries |
| `weights @ v` | `(B, H, T_q, dh)` | one output per query |

- `softmax(dim=-1)`: each query's weights over keys sum to 1, so `out_i = Σ_j w_ij v_j` is a weighted average.
  Example: `scores[0, 0, :] = [2, 0, 1]` → `[0.67, 0.09, 0.24]` → `out_0 = 0.67 v_0 + 0.09 v_1 + 0.24 v_2`.
- Masked keys get `-inf` before softmax → weight 0.
- Multi-head: split `D` into `H` heads of `dh`, `(B, T, D) → (B, H, T, dh)`, heads run like a batch dim.
- Block (post-LN): `h = LN(x + MHA(x))`, `y = LN(h + FFN(h))`, `FFN: D → FF → D`.

---

## 2. Data

```
lists of IDs → SequenceDataset[i] (L,) → DataLoader → collate_pad → ids (B, T), pad_mask (B, T)
                                                     └ BERT: mask_tokens      └ JEPA: collate_jepa
```

```
ids (3, 5)            pad_mask (3, 5)
[[5, 8, 2, 0, 0],     [[1, 1, 1, 0, 0],
 [7, 1, 3, 9, 4],      [1, 1, 1, 1, 1],
 [6, 2, 8, 1, 0]]      [1, 1, 1, 1, 0]]
```

- `T` = longest sequence **in this batch** after cropping to `max_len`; it changes per batch.
- The loader yields `collate_fn(list of samples)`. Without it, `torch.stack` fails on different lengths.
- Fix extra arguments with `partial(collate_pad, pad_id=0, max_len=128)`, not a `lambda` (not picklable with `num_workers > 0` on Windows).

---

## 3. BERT (MLM)

### Masking and loss

```
ids       : [ 7,    1,    3,    9,    0  ]
pad_mask  : [ 1,    1,    1,    1,    0  ]     real vs padding (used by attention)
chosen    : [ F,    T,    F,    F,    F  ]     (rand < p) & (pad_mask == 1)
corrupted : [ 7,   99,    3,    9,    0  ]     model input
labels    : [-100,  1, -100, -100, -100 ]     loss only where chosen
```

- `pad_mask` ≠ MLM mask: a `[MASK]` position is real (`pad_mask = 1`), attention must use it.
- `L = −(1/|M|) Σ_{t∈M} log p(x_t | corrupted)`, `M` = masked positions; `cross_entropy(..., ignore_index=-100)`.
- Random model: loss ≈ `ln V` (4.6 for V = 100), accuracy ≈ `1/V`.
- `BertModel`: `ids (B, T) → TokenInput (B, T, D) → Encoder (B, T, D) → MLMHead (B, T, V)`; `encode()` stops before the head.

### Training step

```python
corrupted, labels = mask_tokens(ids, pad_mask, mask_id, V)   # new mask every step (dynamic)
loss = mlm_loss(model(corrupted, pad_mask), labels)
optimizer.zero_grad(); loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
```

- Order: `zero_grad → backward → clip → step`. Log `loss.item()`, not `loss`.
- `optimizer=None` → `train()` creates AdamW; pass one in to save it or resume.

### Evaluation

| Training | Evaluation |
|---|---|
| `model.train()`, dropout ON | `model.eval()` + `@torch.no_grad()` |
| new random masks | fixed masks: `torch.Generator(device).manual_seed(seed)`, once per call |
| `shuffle=True` | `shuffle=False` |

- Average over **masked tokens**, not batches: `loss_sum += batch_loss × n`, divide by total `n`.
- Never `torch.manual_seed` inside evaluate: it resets training randomness too.
- Restore the previous mode at the end (`model.train(was_training)`).
- Train ↓ + val flat/↑ = overfitting (expected on random data).

### Checkpoints

`{"model": state_dict, "optimizer": state_dict, "epoch": int, "config": dict}`

```python
save_checkpoint("checkpoints/bert.pt", model, optimizer, epoch=20, config=config)
model = BertModel(**read_config(path)).to(device)        # 1. rebuild
optimizer = torch.optim.AdamW(model.parameters())         # 2. after .to(device)
ckpt = load_checkpoint(path, model, optimizer, map_location=device)   # 3. in place
```

- `load_state_dict` is in place; never `model = model.load_state_dict(...)`.
- Save `state_dict()`, not the object. Keys come from attribute names: renaming breaks old checkpoints.

---

## 4. JEPA

```
[ a  b  c  d | e  f | g  h ]        context = seq[:k], target = seq[k+gap:]
  context(k=4)  gap=2  target        k ∈ [1, L−gap−1], gap ∈ [0, min(max_gap, L−2)]
```

| Step | Formula | Shape |
|---|---|---|
| context | `z_c = pool(E_online(context))`, with grad | `(B, D)` |
| target | `z_t = pool(E_target(target))`, `no_grad` | `(B, D)` |
| predict | `ẑ_t = FFN(z_c + gap_emb(gap))` | `(B, D)` |
| loss | `mean((ẑ_t − z_t)²)` | scalar |
| update | `zero_grad → backward → clip → step` (online + predictor), then EMA | |

### Target encoder (EMA)

`θ_target ← m θ_target + (1 − m) θ_online`, `m_s = m0 + (1 − m0) s / S` (m0 ≈ 0.996 → 1)

- `make_target_encoder`: `deepcopy` + `requires_grad_(False)` + `eval()`. Never in the optimizer, never `.train()`.
- In place: `p_t.mul_(m).add_(p_o, alpha=1−m)`. `p_t = m*p_t + ...` changes nothing.
- Buffers (`register_buffer`: fixed positions, BatchNorm stats) are copied, not averaged. This repo has none yet.
- Memory ≈ `1/(1−m)` steps. Early: low m, target catches up. Late: m → 1, stable target.
- Example: `m = 0.99`, target 1.0, online 2.0 → `0.99·1 + 0.01·2 = 1.01`.

### Why these design choices

- **Predictor:** with `‖z_c − z_t‖²`, the encoder must map early and late parts to the same vector, so it erases the progression and can collapse. The predictor learns the change.
- **Gap in the predictor, not the encoder:** `z_c` stays a summary of the past; the encoder never sees the target date (no leakage).
- **`no_grad` on the target:** the stop-gradient. Not strictly needed with frozen weights, but it stays correct if weights are ever shared (`m = 0`, shared embeddings) and saves memory.

### Collapse checks (`common/embedding_eval.py`)

| Check | Formula | Bad sign |
|---|---|---|
| std per dim | `Z.std(0)` → `(D,)` | ≈ 0: full collapse |
| effective rank | `pᵢ = σᵢ / Σσ`, `erank = exp(−Σ pᵢ log pᵢ)`, σ = singular values of centered Z | ≪ D: dimensional collapse |
| linear probe | train only `nn.Linear(D, C)` on frozen Z | ≈ chance |

- Points on one line: `std_mean = 0.70` looks fine but `erank = 1.0`. Check both.
- Probe: `embed` with `shuffle=False` (rows keep label order), standardize with **train** mean/std, full-batch cross-entropy.
- Encoder frozen for the probe: it measures what the embedding already contains, with no disease-specific fine-tuning.
- Watch `std_z` during training: loss → 0 together with `std_z` → 0 is a red flag.

---

## 5. Pretrained parts (`common/pretrained.py`)

Everything downstream only needs `model.encode(ids, pad_mask) → (B, T, D)` and `model.dim`.

| Wrapper | Pretrained part | Note |
|---|---|---|
| `PretrainedEncoder(backbone, dim, freeze)` | whole transformer, `.last_hidden_state (B, T, D_pre)` → `Linear → (B, T, D)` | `ids` from the backbone's **own** tokenizer; `pad_mask` = HF `attention_mask` |
| `ConceptVectorInput(vectors, dim, max_len)` | table `(V, D_pre)`, e.g. text embeddings of code labels | frozen table + trainable `Linear(D_pre, D)` + positions; replaces `TokenInput` |

- `freeze=True` → `requires_grad_(False)` on the backbone; only the projection trains.
- `nn.Embedding.from_pretrained(vectors, freeze=True)`: the table stays fixed during training.

---

## 6. End-to-end (`scripts/run_pipeline.py`)

data → BERT MLM (save `bert.pt`) → JEPA online loaded from BERT, JEPA loss only → compare frozen embeddings → save `jepa.pt`, `jepa_predictor.pt`.

Synthetic run (D = 32, chance 0.50):

| | std_mean | erank | probe |
|---|---|---|---|
| random | 0.37 | 27.2 | 0.87 |
| BERT | 0.71 | 15.6 | 0.98 |
| BERT + JEPA | 0.79 | 8.5 | 1.00 |

- The toy label (two token ranges) is easy, so even a random encoder scores high. The real test is a clinical label on MIMIC.
- erank drops after JEPA (15.6 → 8.5): no full collapse (std is up), but track it on real data.
