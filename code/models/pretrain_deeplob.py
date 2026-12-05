"""D. Pre-train DeepLOB on other Nasdaq stocks, fine-tune it on QQQ / PYPL / NVDA, then distil the students.

Follows research/H3 (LOBERT 2025, Shabashev 2026: pre-train on many symbols, then adapt). The training
days are unchanged (Dec 8-10 2025), so the time split is intact: the extra symbols add data, not future.
  pretrain   DeepLOB from scratch on 16 extra stocks whose Nasdaq book mostly trades at a 1-tick spread
             (results/data/symbol_selection_2025-12-08.csv), 60k random rows per stock-day; early stopping
             on the TARGET stocks' validation day (Dec 11). Paper optimiser (Adam lr 0.01, eps 1), batch 64.
  finetune   start from the pre-trained weights: 1 epoch training only the LSTM + output layer, then all
             layers at lr 0.001, early stopping on validation accuracy (patience 2).
  distill    retrain the tiny conv and the small MLP from the fine-tuned teacher (alone, and averaged with
             cross-fitted LightGBM), alpha 0.5, 3 seeds, same recipe as distill_raw.py.
Compared with the from-scratch DeepLOB (train_deeplob_itch.py) and its students on the test day (Dec 12)
and the untouched out-of-sample days (Dec 16-18 2025, Jun 12 2026).

    python code/models/pretrain_deeplob.py --stage pretrain
    python code/models/pretrain_deeplob.py --stage finetune
    python code/models/pretrain_deeplob.py --stage distill

Outputs: results/pretrain/metrics.json; weights and P(up) files in $HFT_DATA_DIR/deeplob_itch/ (*_ft*).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from models.train_deeplob_itch import STORE, DeepLOB, Split, predict, raw_book, stats  # noqa: E402

EXTRA = ["AMZN", "AAPL", "SBUX", "XEL", "INTC", "MDLZ", "CSCO", "EXC", "KDP", "CSX", "CMCSA", "PEP", "GILD",
         "GOOGL", "AEP", "MSFT"]
OOS_DAYS = ["2025-12-16", "2025-12-17", "2025-12-18", "2026-06-12"]
OUT = config.RESULTS_DIR / "pretrain"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def prev_stats(day, symbols):
    out = {}
    for s in symbols:
        _, X = raw_book(day, s)
        out[s] = stats(X)
        del X
    return out


def fit(model, tr, va, device, epochs, patience, lr, bs=64, params=None, seed=0):
    opt = torch.optim.Adam(params if params is not None else model.parameters(), lr=lr, eps=1.0)
    lossf = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    best, state, bad, hist = -1.0, None, 0, []
    for ep in range(epochs):
        model.train()
        t = time.time()
        perm = rng.permutation(len(tr))
        tot = 0.0
        for i in range(0, len(perm), bs):
            x, y = tr.batch(perm[i:i + bs], device)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        pv = predict(model, va, device)
        acc = accuracy_score(va.y, pv > 0.5)
        hist.append(dict(epoch=ep, train_loss=tot / len(tr), val_acc=acc, val_auc=roc_auc_score(va.y, pv),
                         seconds=time.time() - t))
        log(f"  ep{ep} loss {tot / len(tr):.4f} val acc {acc:.4f} auc {hist[-1]['val_auc']:.4f} ({time.time() - t:.0f}s)")
        if acc > best:
            best, bad, state = acc, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return best, hist


def score(y, p):
    return dict(acc=float(accuracy_score(y, p > 0.5)), auc=float(roc_auc_score(y, p)))


def pretrain(threads):
    torch.set_num_threads(threads)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    log("loading pre-training data (extra symbols)")
    tr = Split(config.SPLIT["train"], {}, symbols=EXTRA, per_day_limit=60_000)
    va = Split(config.SPLIT["val"], prev_stats(config.SPLIT["train"][-1], config.SYMBOLS))
    log(f"pre-train rows {len(tr):,} ({len(EXTRA)} symbols); target validation rows {len(va):,}")
    model = DeepLOB(n_out=2, variant="paper").to(dev)
    best, hist = fit(model, tr, va, dev, epochs=8, patience=2, lr=0.01)
    torch.save(model.state_dict(), STORE / "deeplob_pretrained.pt")
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(pretrain=dict(symbols=EXTRA, rows=len(tr), best_target_val_acc=best, history=hist))
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))


def finetune(threads):
    torch.set_num_threads(threads)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    prev = {}
    tr = Split(config.SPLIT["train"], prev)
    va = Split(config.SPLIT["val"], prev)
    te = Split(config.SPLIT["test"], prev)
    model = DeepLOB(n_out=2, variant="paper").to(dev)
    model.load_state_dict(torch.load(STORE / "deeplob_pretrained.pt", map_location=dev))
    zero_shot = score(te.y, predict(model, te, dev))
    log(f"zero-shot (pre-trained only) test acc {zero_shot['acc']:.4f}")
    head = list(model.lstm.parameters()) + list(model.fc.parameters())
    log("fine-tune phase 1: LSTM + output layer only")
    _, h1 = fit(model, tr, va, dev, epochs=1, patience=1, lr=0.01, params=head)
    log("fine-tune phase 2: all layers, lr 0.001")
    best, h2 = fit(model, tr, va, dev, epochs=8, patience=2, lr=0.001)
    torch.save(model.state_dict(), STORE / "deeplob_ft.pt")
    pt = predict(model, te, dev)
    for name, sp in (("train", tr), ("val", va), ("test", te)):
        np.save(STORE / f"p_up_{name}_ft.npy", pt if name == "test" else predict(model, sp, dev))
    del tr, va
    oos = Split(OOS_DAYS, prev)
    po = predict(model, oos, dev)
    (config.DATA_DIR / "predictions_oos").mkdir(parents=True, exist_ok=True)
    np.save(config.DATA_DIR / "predictions_oos" / "deeplob_ft_test.npy", po.astype(np.float32))
    np.save(config.DATA_DIR / "predictions" / "deeplob_ft_test.npy", pt.astype(np.float32))
    res = json.loads((OUT / "metrics.json").read_text())
    scratch = json.loads((config.RESULTS_DIR / "deeplob_itch" / "metrics.json").read_text())["test"]
    so = config.DATA_DIR / "predictions_oos" / "deeplob_test.npy"
    res["finetune"] = dict(zero_shot_test=zero_shot, best_val_acc=best, history=h1 + h2,
                           test=score(te.y, pt), oos=score(oos.y, po),
                           scratch_test=dict(acc=scratch["acc"], auc=scratch["auc"]),
                           scratch_oos=score(oos.y, np.load(so)) if so.exists() else None)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    log(f"fine-tuned test acc {res['finetune']['test']['acc']:.4f} (scratch {scratch['acc']:.4f}); "
        f"OOS {res['finetune']['oos']['acc']:.4f}")


def distill(threads):
    import torch.nn.functional as F
    from compress.common import load, make, scores, train
    torch.set_num_threads(threads)
    p_ft = np.load(STORE / "p_up_train_ft.npy")
    p_lg = np.load(config.DATA_DIR / "teachers" / "lgbm_train_oof.npy")
    teachers = {"deeplob_ft": p_ft, "ens_ft": (p_ft + p_lg) / 2}
    res = json.loads((OUT / "metrics.json").read_text())
    res["distill"] = {}
    for arch in ("raw_conv", "mlp"):
        D, n_feat, n_sym = load(arch)
        Y = D["train"][3]
        for t in (["deeplob_ft", "ens_ft"] if arch == "raw_conv" else ["ens_ft"]):
            p = torch.from_numpy(teachers[t].astype(np.float32)).to(Y.device)
            tgt = 0.5 * F.one_hot(Y, 2).float() + 0.5 * torch.stack([1 - p, p], 1)
            runs = []
            for seed in (0, 1, 2):
                torch.manual_seed(seed)
                m = make(arch, n_feat, n_sym)
                train(m, arch, D, tgt, seed=seed)
                runs.append(dict(seed=seed, **scores(m, arch, D)))
            key = f"{arch}_kd_{t}"
            res["distill"][key] = dict(runs=runs, test_acc=float(np.mean([r["test"]["acc"] for r in runs])),
                                       oos_acc=float(np.mean([r["oos"]["acc"] for r in runs])) if "oos" in runs[0] else None,
                                       val_loss=float(np.mean([r["val_loss"] for r in runs])))
            log(f"  {key}: test acc {res['distill'][key]['test_acc']:.4f} oos {res['distill'][key]['oos_acc']}")
            (OUT / "metrics.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "finetune", "distill"], required=True)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    {"pretrain": pretrain, "finetune": finetune, "distill": distill}[a.stage](a.threads)


if __name__ == "__main__":
    main()
