"""End-to-end pipeline on synthetic data: BERT (MLM) -> JEPA initialized from BERT -> evaluation.

    1. data      labeled synthetic sequences, train / val split
    2. BERT      MLM pretraining, held-out MLM loss/acc, save checkpoint
    3. JEPA      online = BERT weights, target = EMA copy, predictor; train with the JEPA loss only
    4. compare   random vs BERT vs BERT + JEPA: std, effective rank, linear probe
    5. save      JEPA online encoder + predictor

Run from the repo root:   python scripts/run_pipeline.py
Or in a notebook:         %run ../scripts/run_pipeline.py
"""
from functools import partial

import torch
from torch.utils.data import DataLoader

from data_prepare.dataset import SequenceDataset, collate_pad
from data_prepare.synthetic import labeled_sequences
from bert.model import BertModel
from bert.train import train
from bert.evaluate import evaluate
from jepa.ema import make_target_encoder
from jepa.split import collate_jepa
from jepa.predictor import Predictor
from jepa.train import train_jepa
from common.checkpoint import save_checkpoint, load_checkpoint
from common.embedding_eval import embed, collapse_stats, linear_probe

PAD_ID, MASK_ID, V = 0, 99, 100


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def first_last(values, frac=5):
    n = max(1, len(values) // frac)
    return sum(values[:n]) / n, sum(values[-n:]) / n


def main(n_seqs=300, n_train=240, max_len=8, max_gap=2, bert_epochs=30, jepa_epochs=30,
         ckpt_dir="checkpoints", seed=0):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = dict(vocab_size=V, dim=32, max_len=max_len, num_heads=4, ff_dim=64, num_layers=2)

    # ------------------------------------------------------------------ 1. data
    section("1. Data")
    g = torch.Generator().manual_seed(seed)
    seqs, labels = labeled_sequences(n_seqs, max_len=max_len, generator=g)     # list, (N,)
    seqs_tr, seqs_va = seqs[:n_train], seqs[n_train:]
    y_tr, y_va = labels[:n_train], labels[n_train:]                            # (N_tr,), (N_va,)

    collate = partial(collate_pad, pad_id=PAD_ID, max_len=max_len)
    collate_j = partial(collate_jepa, pad_id=PAD_ID, max_len=max_len, max_gap=max_gap)
    loader_mlm = DataLoader(SequenceDataset(seqs_tr), batch_size=16, shuffle=True, collate_fn=collate)
    loader_jepa = DataLoader(SequenceDataset(seqs_tr), batch_size=16, shuffle=True, collate_fn=collate_j)
    loader_tr = DataLoader(SequenceDataset(seqs_tr), batch_size=64, shuffle=False, collate_fn=collate)
    loader_va = DataLoader(SequenceDataset(seqs_va), batch_size=64, shuffle=False, collate_fn=collate)

    ids, pad_mask = next(iter(loader_mlm))
    ctx_ids, ctx_mask, tgt_ids, tgt_mask, gap = next(iter(loader_jepa))
    print(f"device {device} | {len(seqs_tr)} train / {len(seqs_va)} val sequences | "
          f"class balance train {y_tr.float().mean():.2f}")
    print(f"MLM batch : ids {tuple(ids.shape)}  pad_mask {tuple(pad_mask.shape)}")
    print(f"JEPA batch: ctx {tuple(ctx_ids.shape)}  tgt {tuple(tgt_ids.shape)}  gap {tuple(gap.shape)}")
    print(f"example   : seq {seqs_tr[0]}  label {y_tr[0].item()}")

    def probe_report(model):
        Z_tr, Z_va = embed(model, loader_tr), embed(model, loader_va)          # (N_tr, D), (N_va, D)
        r = collapse_stats(Z_tr)
        r["probe"] = linear_probe(Z_tr, y_tr, Z_va, y_va, n_classes=2)
        return r

    results = {"random": probe_report(BertModel(**config).to(device))}

    # ------------------------------------------------------------------ 2. BERT
    section("2. BERT: MLM pretraining")
    bert = BertModel(**config).to(device)
    n_params = sum(p.numel() for p in bert.parameters())
    print(f"BertModel: {n_params:,} parameters")
    before = evaluate(bert, loader_va, MASK_ID, V, mask_prob=0.3, seed=0)
    opt = torch.optim.AdamW(bert.parameters(), lr=1e-3)
    losses = train(bert, loader_mlm, epochs=bert_epochs, lr=1e-3, mask_id=MASK_ID, vocab_size=V,
                   mask_prob=0.3, optimizer=opt)
    after = evaluate(bert, loader_va, MASK_ID, V, mask_prob=0.3, seed=0)
    f, l = first_last(losses)
    print(f"train loss    {f:.3f} -> {l:.3f}   ({len(losses)} steps, ln(V) = {torch.log(torch.tensor(V * 1.0)):.2f})")
    print(f"val MLM loss  {before['loss']:.3f} -> {after['loss']:.3f}")
    print(f"val MLM acc   {before['acc']:.3f} -> {after['acc']:.3f}   (chance 1/V = {1 / V:.2f})")
    bert_path = f"{ckpt_dir}/bert.pt"
    save_checkpoint(bert_path, bert, opt, epoch=bert_epochs, config=config)
    print(f"saved {bert_path}")
    results["BERT"] = probe_report(bert)

    # ------------------------------------------------------------------ 3. JEPA
    section("3. JEPA: initialized from BERT, JEPA loss only")
    online = BertModel(**config).to(device)
    load_checkpoint(bert_path, online, map_location=device)                    # online = BERT weights
    same = all(torch.equal(a, b) for a, b in zip(online.parameters(), bert.parameters()))
    target = make_target_encoder(online)                                       # frozen EMA copy
    predictor = Predictor(dim=config["dim"], hidden=64, max_gap=max_gap).to(device)
    print(f"online loaded from BERT: {same} | target frozen: "
          f"{all(not p.requires_grad for p in target.parameters())} | predictor "
          f"{sum(p.numel() for p in predictor.parameters()):,} parameters")
    losses, stds = train_jepa(online, target, predictor, loader_jepa, epochs=jepa_epochs, lr=1e-3, m0=0.996)
    f, l = first_last(losses)
    fs, ls = first_last(stds)
    print(f"JEPA loss     {f:.4f} -> {l:.4f}   ({len(losses)} steps)")
    print(f"std_z (batch) {fs:.4f} -> {ls:.4f}   (-> 0 would mean collapse)")
    results["BERT + JEPA"] = probe_report(online)

    # ------------------------------------------------------------------ 4. compare
    section("4. Frozen embeddings: random vs BERT vs BERT + JEPA")
    print(f"{'':14s}{'std_mean':>10s}{'std_min':>10s}{'erank':>8s}{'probe':>8s}")
    for name, r in results.items():
        print(f"{name:14s}{r['std_mean']:10.3f}{r['std_min']:10.3f}{r['erank']:8.1f}{r['probe']:8.2f}")
    print(f"D = {config['dim']} (max erank), probe chance = 0.50")

    # ------------------------------------------------------------------ 5. save
    section("5. Save")
    jepa_path = f"{ckpt_dir}/jepa.pt"
    save_checkpoint(jepa_path, online, epoch=jepa_epochs, config=config)
    torch.save(predictor.state_dict(), f"{ckpt_dir}/jepa_predictor.pt")
    print(f"saved {jepa_path} and {ckpt_dir}/jepa_predictor.pt")
    return results


if __name__ == "__main__":
    main()
