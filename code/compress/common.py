"""Shared pieces for the compression experiments (pruning, quantisation) and the cascade.

Students (same as distill.py / distill_raw.py):
  mlp       models.mlp.MLP: 34 features + 4-d symbol embedding -> 64 -> 32 -> 2           (4,654 params)
  raw_conv  models.students.RawConv: features + Conv1d over the last 10 updates x 20 values (8,414 params)
Training target: the distillation target of the variant with the lowest mean VALIDATION loss in
results/distill (mlp) or results/distill_raw (raw_conv). Early stopping on validation loss vs the true
labels. Splits: train Dec 8-10, validate Dec 11 (all selection), test Dec 12, out-of-sample Dec 16-18 +
Jun 12 2026 (reported only).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from data import features_event as fe  # noqa: E402

import os
# Training device: the Apple GPU trains the tiny conv ~50x faster than the CPU (6 s vs 100-320 s per epoch).
DEV = os.environ.get("COMPRESS_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
TEACH_DIR = config.DATA_DIR / "teachers"
RAW_DIR = config.DATA_DIR / "raw_student"
OOS_DAYS = ["2025-12-16", "2025-12-17", "2025-12-18", "2026-06-12"]


def matrix(df, cols, mean=None, std=None):
    X = np.nan_to_num(df.select(cols).to_numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if mean is None:
        mean, std = X.mean(0), X.std(0) + 1e-6
    return (X - mean) / std, mean, std


def best_variant(arch):
    """(variant name, teacher, alpha) chosen by lowest mean validation loss over seeds."""
    if arch == "mlp":
        r = json.loads((config.RESULTS_DIR / "distill" / "metrics.json").read_text())["variants"]
        cands = {k: np.mean([x["val_loss"] for x in v["runs"]]) for k, v in r.items()}
    else:
        r = json.loads((config.RESULTS_DIR / "distill_raw" / "metrics.json").read_text())
        r = {k.removeprefix(arch + "_"): v for k, v in r.items() if v["arch"] == arch}
        cands = {k: np.mean([x["val_loss"] for x in v["runs"]]) for k, v in r.items()}
    k = min(cands, key=cands.get)
    return k, r[k]["teacher"], r[k]["alpha"]


def teacher_probs(name, deeplob_file="p_up_train_seed0.npy"):
    p_dl = np.load(config.DATA_DIR / "deeplob_itch" / deeplob_file) if name in ("deeplob", "ens") else None
    p_lg = np.load(TEACH_DIR / "lgbm_train_oof.npy") if name in ("lgbm", "ens") else None
    return {"deeplob": p_dl, "lgbm": p_lg, "ens": None if p_dl is None or p_lg is None else (p_dl + p_lg) / 2}[name]


def load(arch, with_oos=True, device=None):
    """Tensors for train / val / test / oos: (X, R or None, S, Y), on `device` (default DEV)."""
    device = device or DEV
    tr, va, te = (fe.load(config.SPLIT[k], config.SYMBOLS) for k in ("train", "val", "test"))
    cols = [c for c in fe.feature_names(tr) if c != "sym"]
    Xtr, m, s = matrix(tr, cols)
    sidx = {v: i for i, v in enumerate(sorted(tr["sym"].unique().to_list()))}

    def pack(df, name):
        X = torch.from_numpy(matrix(df, cols, m, s)[0] if name != "train" else Xtr)
        S = torch.tensor([sidx[v] for v in df["sym"].to_list()])
        Y = torch.from_numpy(df["y_next"].to_numpy().astype(np.int64))
        R = None
        if arch != "mlp":
            R = torch.from_numpy(np.load(RAW_DIR / f"{name}.npy").astype(np.float32))
            assert len(R) == len(Y), name
        return (X, R, S, Y)

    D = {"train": pack(tr, "train"), "val": pack(va, "val"), "test": pack(te, "test")}
    if with_oos and (RAW_DIR / "oos.npy").exists() or (with_oos and arch == "mlp"):
        try:
            D["oos"] = pack(fe.load(OOS_DAYS, config.SYMBOLS), "oos")
        except FileNotFoundError:
            pass
    D = {k: tuple(None if t is None else t.to(device) for t in v) for k, v in D.items()}
    return D, len(cols), len(sidx)


def kd_target(arch, Y):
    var, teacher, alpha = best_variant(arch)
    if teacher is None:
        return F.one_hot(Y, 2).float(), var
    p = torch.from_numpy(teacher_probs(teacher).astype(np.float32)).to(Y.device)
    return alpha * F.one_hot(Y, 2).float() + (1 - alpha) * torch.stack([1 - p, p], 1), var


def make(arch, n_feat, n_sym, widths=None, device=None):
    from models.mlp import MLP
    from models.students import RawConv
    if arch == "mlp":
        m = MLP(n_feat, list(widths or (64, 32)), n_sym, n_out=2)
    elif widths is None:
        m = RawConv(n_feat, n_sym)
    else:
        ch, h1, h2 = widths
        m = RawConv(n_feat, n_sym, ch=ch, hidden=(h1, h2))
    return m.to(device or DEV)


def fwd(model, arch, X, R, S):
    return model(X, S) if arch == "mlp" else model(X, R, S)


def prunable(model):
    """(name, parameter) for every Linear / Conv1d weight (biases and the embedding are not pruned)."""
    return [(n, p) for n, p in model.named_parameters() if n.endswith("weight") and p.dim() >= 2
            and not n.startswith("emb")]


def apply_masks(model, masks):
    if masks:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in masks:
                    p.mul_(masks[n])


def train(model, arch, D, tgt, masks=None, epochs=20, lr=1e-3, bs=4096, patience=3, seed=0,
          save_at_epoch=None, wd=1e-4):
    """Soft-target CE; masks re-applied after every step; early stopping on val loss vs true labels.
    Returns (best_state, best_val_loss, state saved after `save_at_epoch` epochs or None)."""
    torch.manual_seed(seed)
    X, R, S, Y = D["train"]
    apply_masks(model, masks)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, bad, early = np.inf, None, 0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Y), device=Y.device)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = fwd(model, arch, X[idx], None if R is None else R[idx], S[idx])
            loss = -(tgt[idx] * torch.log_softmax(out, 1)).sum(1).mean()
            loss.backward()
            opt.step()
            apply_masks(model, masks)
        sched.step()
        if save_at_epoch is not None and ep + 1 == save_at_epoch:
            early = {k: v.clone() for k, v in model.state_dict().items()}
        vl = val_loss(model, arch, D["val"])
        if vl < best - 1e-5:
            best, bad, best_state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return best_state, best, early


@torch.no_grad()
def probs(model, arch, split, bs=200_000):
    model.eval()
    X, R, S, _ = split
    out = [torch.softmax(fwd(model, arch, X[i:i + bs], None if R is None else R[i:i + bs], S[i:i + bs]), 1)[:, 1]
           for i in range(0, len(X), bs)]
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def val_loss(model, arch, split):
    p = probs(model, arch, split).clip(1e-7, 1 - 1e-7)
    y = split[3].cpu().numpy()
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def scores(model, arch, D):
    from sklearn.metrics import roc_auc_score
    r = {}
    for k in ("val", "test", "oos"):
        if k in D:
            p, y = probs(model, arch, D[k]), D[k][3].cpu().numpy()
            r[k] = dict(acc=float(((p > 0.5) == y).mean()), auc=float(roc_auc_score(y, p)))
    r["val_loss"] = val_loss(model, arch, D["val"])
    return r


def disk_ok(min_gb=5):
    import shutil
    return shutil.disk_usage(Path.home()).free / 1e9 >= min_gb


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)
