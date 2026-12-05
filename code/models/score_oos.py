"""Score every model on untouched out-of-sample days: Dec 16-18 2025 and Jun 12 2026.

None of these days was used for training, early stopping, model selection or any design decision
(Dec 12, the test day, was looked at repeatedly while the project developed; these were not).
Models are fitted exactly as before on Dec 8-10 with Dec 11 for early stopping, then predict the new days.
Normalisation that depends on the previous day (DeepLOB, raw windows) chains Dec 12 -> Dec 16 -> ... ;
Jun 12 2026 uses Dec 18 as its "previous day" (6-month gap: a deliberate distribution-shift test).

    python code/models/score_oos.py --family trees     # rule, logistic, LightGBM  (separate process:
    python code/models/score_oos.py --family torch     # MLPs, distilled students, DeepLOB  libomp clash)
    python code/models/score_oos.py --family report    # per-day accuracy / AUC -> results/oos/metrics.json

Writes $HFT_DATA_DIR/predictions_oos/{test_rows.parquet, <model>_test.npy} with the same model names as the
test-day predictions, so `latency_sim.py --pred-dir $HFT_DATA_DIR/predictions_oos --tag _oos` runs unchanged.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from data import features_event as fe  # noqa: E402

OOS_DAYS = ["2025-12-16", "2025-12-17", "2025-12-18", "2026-06-12"]
OUT_DIR = config.DATA_DIR / "predictions_oos"
RES = config.RESULTS_DIR / "oos"


def rows_and_splits():
    tr = fe.load(config.SPLIT["train"], config.SYMBOLS)
    va = fe.load(config.SPLIT["val"], config.SYMBOLS)
    oos = fe.load(OOS_DAYS, config.SYMBOLS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (OUT_DIR / "test_rows.parquet").exists():
        oos.select("ts", "sym", "day", "y_next", "dt_next_ms", "spread").write_parquet(OUT_DIR / "test_rows.parquet")
    return tr, va, oos


def trees(threads):
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from models.distill import LGB_PARAMS, matrix
    tr, va, oos = rows_and_splits()
    cols = [c for c in fe.feature_names(tr) if c != "sym"]
    out = {"rule_qi": np.clip(0.5 + 0.5 * oos["qi1"].to_numpy(), 0, 1)}
    syms = sorted(tr["sym"].unique().to_list())
    oh = lambda d: (d["sym"].to_numpy()[:, None] == np.array(syms)[None, :]).astype(np.float32)  # noqa: E731
    Xtr, m, s = matrix(tr, cols)
    Xo, _, _ = matrix(oos, cols, m, s)
    lr = LogisticRegression(max_iter=500).fit(np.hstack([Xtr, oh(tr)]), tr["y_next"].to_numpy())
    out["logreg"] = lr.predict_proba(np.hstack([Xo, oh(oos)]))[:, 1]
    f = cols + ["sym"]
    dtr = lgb.Dataset(tr.select(f).to_pandas(), tr["y_next"].to_numpy(), categorical_feature=["sym"])
    dva = lgb.Dataset(va.select(f).to_pandas(), va["y_next"].to_numpy(), reference=dtr)
    mdl = lgb.train(dict(LGB_PARAMS, num_threads=threads), dtr, 3000, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
    out["lgbm"] = mdl.predict(oos.select(f).to_pandas(), num_iteration=mdl.best_iteration)
    save(out, oos)


def fit_raw_student(cls, D, tgt, Dva, n_feat, n_sym, seed, epochs=20, bs=4096):
    """Same recipe as distill_raw.py: soft CE, AdamW 1e-3, cosine, early stop on val loss vs true labels."""
    import torch
    import torch.nn.functional as F
    from models.distill import soft_ce
    torch.manual_seed(seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"   # ~50x faster than CPU for the tiny conv
    D = tuple(t.to(dev) for t in D)
    Dva = tuple(t.to(dev) for t in Dva)
    tgt = tgt.to(dev)
    X, R, S, y = D
    model = cls(n_feat, n_sym).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(y), device=y.device)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            soft_ce(model(X[idx], R[idx], S[idx]), tgt[idx]).backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = F.cross_entropy(model(*Dva[:3]), Dva[3]).item()
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    model.load_state_dict(state)
    return model.eval()


def torch_models(threads):
    import torch
    import torch.nn.functional as F
    from models import mlp
    from models.distill import TEACH_DIR, matrix, train_student
    from models.distill_raw import RAW_DIR, raw_windows
    from models.students import STUDENTS
    from models.train_deeplob_itch import STORE, Split, predict as dl_predict, raw_book, stats
    import importlib.util
    torch.set_num_threads(threads)
    tr, va, oos = rows_and_splits()
    cols = [c for c in fe.feature_names(tr) if c != "sym"]
    Xtr, m, s = matrix(tr, cols)
    Xva, _, _ = matrix(va, cols, m, s)
    Xo, _, _ = matrix(oos, cols, m, s)
    sidx = {v: i for i, v in enumerate(sorted(tr["sym"].unique().to_list()))}
    S = lambda d: torch.tensor([sidx[v] for v in d["sym"].to_list()])  # noqa: E731
    Y = lambda d: torch.from_numpy(d["y_next"].to_numpy().astype(np.int64))  # noqa: E731
    A_tr = (torch.from_numpy(Xtr), S(tr), Y(tr))
    A_va = (torch.from_numpy(Xva), S(va), Y(va))
    Xo_t, So = torch.from_numpy(Xo), S(oos)
    out = {}

    t = time.time()
    model, _ = mlp.train("small", A_tr, A_va, len(cols), len(sidx), "cpu", 20, 1e-3, 4096, n_out=2, verbose=False)
    out["mlp_small"] = mlp.predict(model, Xo_t, So, "cpu")[:, 1]
    lg = torch.from_numpy(np.load(TEACH_DIR / "lgbm_train_oof.npy").astype(np.float32))
    model, _, _ = train_student(A_tr, lg, A_va, len(cols), len(sidx), 0.5, 0)
    with torch.no_grad():
        out["mlp_small_kd_lgbm_a0.5"] = torch.softmax(model(Xo_t, So), 1)[:, 1].numpy()
    print(f"small MLPs {time.time() - t:.0f}s", flush=True)

    # DeepLOB: previous-day statistics chain from the test day (Dec 12)
    t = time.time()
    prev = {}
    for sym in config.SYMBOLS:
        _, X = raw_book(config.SPLIT["test"][0], sym)
        prev[sym] = stats(X)
        del X
    sp = Split(OOS_DAYS, prev)
    assert (sp.y == oos["y_next"].to_numpy()).all(), "row order mismatch"
    spec = importlib.util.spec_from_file_location("deeplob", config.REPO / "deeplob_reproduction" / "deeplob.py")
    dlm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dlm)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = dlm.DeepLOB(n_out=2, variant="paper").to(dev)
    net.load_state_dict(torch.load(STORE / "deeplob_itch_seed0.pt", map_location=dev))
    out["deeplob"] = dl_predict(net, sp, dev)
    W = raw_windows(sp)
    np.save(RAW_DIR / "oos.npy", W)            # reused by the compression experiments (code/compress)
    R_oos = torch.from_numpy(W.astype(np.float32))
    del W
    del sp
    print(f"DeepLOB + raw windows {time.time() - t:.0f}s", flush=True)

    # raw-window students: the variant with the lowest mean validation loss in results/distill_raw
    t = time.time()
    rm = json.loads((config.RESULTS_DIR / "distill_raw" / "metrics.json").read_text())
    p_dl = np.load(config.DATA_DIR / "deeplob_itch" / "p_up_train_seed0.npy")
    teachers = {"deeplob": p_dl, "lgbm": lg.numpy(), "ens": (p_dl + lg.numpy()) / 2}
    D = (A_tr[0], torch.from_numpy(np.load(RAW_DIR / "train.npy").astype(np.float32)), A_tr[1], A_tr[2])
    Dva = (A_va[0], torch.from_numpy(np.load(RAW_DIR / "val.npy").astype(np.float32)), A_va[1], A_va[2])
    for arch, cls in STUDENTS.items():
        cands = {k: np.mean([r["val_loss"] for r in v["runs"]]) for k, v in rm.items() if v["arch"] == arch}
        best = min(cands, key=cands.get)
        var, teacher, alpha = best.removeprefix(arch + "_"), rm[best]["teacher"], rm[best]["alpha"]
        soft = torch.zeros(len(D[3])) if teacher is None else torch.from_numpy(teachers[teacher].astype(np.float32))
        tgt = alpha * F.one_hot(D[3], 2).float() + (1 - alpha) * torch.stack([1 - soft, soft], 1)
        net = fit_raw_student(cls, D, tgt, Dva, len(cols), len(sidx), seed=0)
        dv = next(net.parameters()).device
        with torch.no_grad():
            out[f"student_{arch}_{var}"] = torch.cat([
                torch.softmax(net(Xo_t[i:i + 200_000].to(dv), R_oos[i:i + 200_000].to(dv), So[i:i + 200_000].to(dv)), 1)[:, 1].cpu()
                for i in range(0, len(Xo_t), 200_000)]).numpy()
        print(f"  {arch} ({var}) done", flush=True)
    print(f"raw students {time.time() - t:.0f}s", flush=True)
    save(out, oos)


def save(out, oos):
    from sklearn.metrics import accuracy_score
    y = oos["y_next"].to_numpy()
    for k, v in out.items():
        np.save(OUT_DIR / f"{k}_test.npy", np.asarray(v, np.float32))
        print(f"  {k}: OOS acc {accuracy_score(y, v > 0.5):.4f}", flush=True)


def report():
    from sklearn.metrics import accuracy_score, roc_auc_score
    rows = pl.read_parquet(OUT_DIR / "test_rows.parquet")
    y, day = rows["y_next"].to_numpy(), rows["day"].to_numpy()
    res = {}
    for p in sorted(OUT_DIR.glob("*_test.npy")):
        v = np.load(p)
        name = p.stem.removesuffix("_test")
        res[name] = {"all": dict(acc=float(accuracy_score(y, v > 0.5)), auc=float(roc_auc_score(y, v)))}
        for d in OOS_DAYS:
            mk = day == d
            res[name][d] = dict(acc=float(accuracy_score(y[mk], v[mk] > 0.5)), auc=float(roc_auc_score(y[mk], v[mk])))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "metrics.json").write_text(json.dumps(dict(days=OOS_DAYS, n_rows=int(len(y)), models=res), indent=1))
    print(f"{'model':28s} " + " ".join(f"{d:>10s}" for d in OOS_DAYS + ['all']))
    for k, r in res.items():
        print(f"{k:28s} " + " ".join(f"{r[d]['acc']:10.4f}" for d in OOS_DAYS + ["all"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["trees", "torch", "report"], required=True)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    {"trees": lambda: trees(a.threads), "torch": lambda: torch_models(a.threads), "report": report}[a.family]()


if __name__ == "__main__":
    main()
