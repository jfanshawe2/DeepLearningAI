"""Distillation methods comparison: the variants recommended in research/C and research/H3 (K1, K5, K6, D2, D5, D6).

Students: small MLP (34 features, 4.7k params) and tiny conv (features + last 10 book updates, 8.4k params).
Standard KD (the reference, Hinton 2015): alpha * CE(true label) + (1 - alpha) * tau^2 * CE(teacher soft label at tau),
alpha = 0.5, teacher = each student's best teacher so far (MLP: cross-fitted LightGBM; tiny conv: DeepLOB + LightGBM).

Methods
  kd_tau     temperature tau in {1, 2, 4} on the teacher's logit (classic KD); tau chosen on validation
  logit      regression on the teacher's logit (MSE between student and teacher logits) instead of probabilities (D2)
  fitnets    tiny conv only: + beta * MSE(projection of the student's last hidden layer, DeepLOB's LSTM state) (K1);
             beta in {0.1, 1} chosen on validation
  born       born-again (K5): generation 2 is trained on generation 1's probabilities (same architecture) + true labels
  extra      teacher-labelled extra data (K6 / D5): +~2.4M book updates from the training days that were not in the
             thinned training rows, labelled only by the teachers (DeepLOB in-sample, LightGBM cross-fitted)
  latency    latency-matched teacher (D6): the target is the direction of the first mid change AFTER t + L (the move a
             model acting L later actually faces), L in {0.1, 1} ms. Arms: student trained on y as usual (std),
             trained directly on y_L, distilled from a LightGBM teacher trained on y_L, and (L = 1 ms) distilled from
             a DeepLOB retrained on y_L. Scored by accuracy on y_L.
  tree       distil into a small tree ensemble (research C): LightGBM with 15 leaves on hard labels vs on soft labels
Selection on the validation day (Dec 11) only; 3 seeds; test (Dec 12) and untouched days (Dec 16-18, Jun 12) reported.

Stages (run in this order; LightGBM stages in their own processes because of the torch/lightgbm libomp clash):
  python code/models/distill_methods.py prep_hidden          # GPU: DeepLOB LSTM state on training rows
  python code/models/distill_methods.py prep_extra_feats     # CPU: extra rows from the training days
  python code/models/distill_methods.py prep_extra_lgbm      # CPU: cross-fitted LightGBM labels on them
  python code/models/distill_methods.py prep_extra_deeplob   # GPU: DeepLOB labels + raw windows on them
  python code/models/distill_methods.py prep_latency         # CPU: y_L labels + latency-matched LightGBM teachers
  python code/models/distill_methods.py run                  # GPU: all student methods
  python code/models/distill_methods.py tree                 # CPU: tree students
  python code/models/distill_methods.py deeplob_latency      # GPU: DeepLOB retrained on y_L (L = 1 ms), ~2 h
  python code/models/distill_methods.py run_latency_deeplob  # GPU: students distilled from it
  python code/models/distill_methods.py report               # table + figure

Outputs: results/distill_methods/{metrics.json, summary.md, distill_methods.png}; artefacts in $HFT_DATA_DIR/distill_methods.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from data import features_event as fe  # noqa: E402

DM = config.DATA_DIR / "distill_methods"
OUT = config.RESULTS_DIR / "distill_methods"
OOS_DAYS = ["2025-12-16", "2025-12-17", "2025-12-18", "2026-06-12"]
SEEDS = [0, 1, 2]
LATS = [0.1, 1.0]                 # ms
EXTRA_PER_STOCK_DAY = 300_000
LGB_TREES = 386


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def split_days(name):
    return {"train": config.SPLIT["train"], "val": config.SPLIT["val"], "test": config.SPLIT["test"], "oos": OOS_DAYS}[name]


# ---------------------------------------------------------------------------------------------------- preparation
def prep_hidden():
    """DeepLOB's last LSTM hidden state (64-d) for every training row (FitNets target)."""
    import torch
    from models.train_deeplob_itch import STORE, DeepLOB, Split
    DM.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = DeepLOB(n_out=2, variant="paper").to(dev).eval()
    net.load_state_dict(torch.load(STORE / "deeplob_itch_seed0.pt", map_location=dev))
    sp = Split(config.SPLIT["train"], {})
    out = []
    with torch.no_grad():
        for i in range(0, len(sp), 2048):
            x, _ = sp.batch(np.arange(i, min(i + 2048, len(sp))), dev)
            h = net.conv3(net.conv2(net.conv1(x)))
            h = torch.cat([net.inp1(h), net.inp2(h), net.inp3(h)], 1).permute(0, 2, 1, 3).flatten(2)
            o, _ = net.lstm(h)
            out.append(o[:, -1].cpu().half())
    H = torch.cat(out).numpy()
    np.save(DM / "hidden_train.npy", H)
    log("hidden", H.shape)


def extra_dir():
    return DM / "features_extra"


def prep_extra_feats():
    """Rows from the training days that are NOT in the thinned training set (up to 300k per stock-day)."""
    fe.MAX_ROWS = 10**9
    rng = np.random.default_rng(0)
    for d in config.SPLIT["train"]:
        (extra_dir() / d).mkdir(parents=True, exist_ok=True)
        for s in config.SYMBOLS:
            b = pl.read_parquet(config.DATA_DIR / "book_events" / d / f"{s}.parquet")
            full = fe.make_features(b, config.CANDIDATES.index(s))
            used = set(pl.read_parquet(fe.OUT_DIR / d / f"{s}.parquet", columns=["ts"])["ts"].to_list())
            cand = full.filter(~pl.col("ts").is_in(list(used)))
            n = min(EXTRA_PER_STOCK_DAY, cand.height)
            cand = cand[np.sort(rng.choice(cand.height, n, replace=False))]
            cand.write_parquet(extra_dir() / d / f"{s}.parquet")
            log(f"extra {d} {s}: {n:,} of {full.height:,} rows")


def load_extra():
    return pl.concat([pl.read_parquet(extra_dir() / d / f"{s}.parquet").with_columns(pl.lit(d).alias("day"))
                      for d in config.SPLIT["train"] for s in config.SYMBOLS])


def lgb_params(threads):
    from models.distill import LGB_PARAMS
    return dict(LGB_PARAMS, num_threads=threads)


def prep_extra_lgbm(threads=8):
    """Cross-fitted LightGBM P(up) on the extra rows: each day labelled by a model trained on the other two."""
    import lightgbm as lgb
    days = config.SPLIT["train"]
    parts = [fe.load([d], config.SYMBOLS) for d in days]
    ex = load_extra()
    f = [c for c in fe.feature_names(parts[0]) if c != "sym"] + ["sym"]
    out = np.zeros(ex.height, np.float32)
    for i, d in enumerate(days):
        tr = pl.concat([p for j, p in enumerate(parts) if j != i])
        m = lgb.train(lgb_params(threads), lgb.Dataset(tr.select(f).to_pandas(), tr["y_next"].to_numpy(),
                                                       categorical_feature=["sym"]), LGB_TREES)
        mask = (ex["day"] == d).to_numpy()
        out[mask] = m.predict(ex.filter(pl.col("day") == d).select(f).to_pandas())
        log("extra lgbm", d)
    np.save(DM / "extra_lgbm.npy", out)


def prep_extra_deeplob():
    """DeepLOB P(up) and the tiny conv's raw windows on the extra rows."""
    import torch
    import models.train_deeplob_itch as T
    from models.distill_raw import raw_windows
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = T.DeepLOB(n_out=2, variant="paper").to(dev).eval()
    net.load_state_dict(torch.load(T.STORE / "deeplob_itch_seed0.pt", map_location=dev))
    T.FEAT_DIR = extra_dir()                       # Split reads its rows from here
    sp = T.Split(config.SPLIT["train"], {})
    assert len(sp) == load_extra().height
    np.save(DM / "extra_deeplob.npy", T.predict(net, sp, dev).astype(np.float32))
    np.save(DM / "extra_raw.npy", raw_windows(sp))
    log("extra deeplob + raw windows", len(sp))


def y_after(days, L_ms):
    """Direction of the first mid change strictly after t + L for every feature row of `days` (fe.load order);
    -1 when there is none before the end of the data."""
    out = []
    for d in days:
        for s in config.SYMBOLS:
            ts = pl.read_parquet(fe.OUT_DIR / d / f"{s}.parquet", columns=["ts"])["ts"].to_numpy()
            b = pl.read_parquet(config.DATA_DIR / "book_events" / d / f"{s}.parquet", columns=["ts", "bp1", "ap1"])
            b = b.unique("ts", keep="last", maintain_order=True)
            tb = b["ts"].to_numpy()
            mid = (b["bp1"].to_numpy().astype(np.float64) + b["ap1"].to_numpy()) / 2
            chg = np.nonzero(np.r_[False, np.diff(mid) != 0])[0]
            k = np.searchsorted(tb, ts + int(L_ms * 1e6), side="right")       # first update after t + L
            cur = mid[np.maximum(k - 1, 0)]
            ci = np.searchsorted(chg, k)
            ok = ci < len(chg)
            nxt = chg[np.minimum(ci, len(chg) - 1)]
            out.append(np.where(ok, (mid[nxt] > cur).astype(np.int8), -1).astype(np.int8))
    return np.concatenate(out)


def prep_latency(threads=8):
    """y_L for every split, and cross-fitted latency-matched LightGBM teachers on the training rows."""
    import lightgbm as lgb
    DM.mkdir(parents=True, exist_ok=True)
    for L in LATS:
        for name in ("train", "val", "test", "oos"):
            y = y_after(split_days(name), L)
            np.save(DM / f"yL{L}_{name}.npy", y)
            log(f"y_L L={L} {name}: {len(y):,} rows, {(y < 0).mean():.4f} undefined, up share {(y[y >= 0]).mean():.3f}")
        days = config.SPLIT["train"]
        parts = [fe.load([d], config.SYMBOLS) for d in days]
        yl = np.load(DM / f"yL{L}_train.npy")
        sizes = np.cumsum([0] + [p.height for p in parts])
        f = [c for c in fe.feature_names(parts[0]) if c != "sym"] + ["sym"]
        oof = np.zeros(sizes[-1], np.float32)
        for i in range(len(days)):
            idx = np.concatenate([np.arange(sizes[j], sizes[j + 1]) for j in range(len(days)) if j != i])
            tr = pl.concat([p for j, p in enumerate(parts) if j != i])
            yy = yl[idx]
            keep = yy >= 0
            m = lgb.train(lgb_params(threads), lgb.Dataset(tr.select(f).to_pandas()[keep], yy[keep],
                                                           categorical_feature=["sym"]), LGB_TREES)
            oof[sizes[i]:sizes[i + 1]] = m.predict(parts[i].select(f).to_pandas())
            log(f"latency teacher L={L}: fold {days[i]}")
        np.save(DM / f"lgbmL{L}_train_oof.npy", oof)


# ---------------------------------------------------------------------------------------------------- training
def student_hidden(model, arch, X, R, S):
    """Last hidden layer (32-d) and logits of a student."""
    import torch
    if arch == "mlp":
        h = torch.cat([X, model.emb(S)], 1)
    else:
        z = model.conv(R.transpose(1, 2)).flatten(1)
        h = torch.cat([X, z, model.emb(S)], 1)
    h = model.net[3](model.net[2](model.net[1](model.net[0](h))))
    return h, model.net[4](h)


def fit(arch, D, y, yv, p=None, seed=0, alpha=0.5, tau=1.0, loss="kd", H=None, beta=0.0, extra=None,
        epochs=20, patience=3, bs=4096, lr=1e-3):
    """Generic student trainer. y / yv: hard labels for train / val (-1 = undefined, masked). p: teacher P(up) per
    training row (or None). extra: dict(X, R, S, p) of additional teacher-labelled rows without hard labels."""
    import torch
    import torch.nn.functional as F
    from compress.common import make
    dev = D["train"][0].device
    torch.manual_seed(seed)
    X, R, S, _ = D["train"]
    Y = torch.as_tensor(y, device=dev).long()
    P = None if p is None else torch.as_tensor(np.asarray(p, np.float32), device=dev)
    if extra is not None:
        X = torch.cat([X, extra["X"]]); S = torch.cat([S, extra["S"]])
        R = None if R is None else torch.cat([R, extra["R"]])
        Y = torch.cat([Y, torch.full((len(extra["X"]),), -1, device=dev)])
        P = torch.cat([P, torch.as_tensor(extra["p"], device=dev)])
    Zt = None if P is None else torch.log(P.clamp(1e-4, 1 - 1e-4) / (1 - P.clamp(1e-4, 1 - 1e-4)))
    model = make(arch, X.shape[1], int(S.max()) + 1)
    proj = torch.nn.Linear(32, H.shape[1]).to(dev) if H is not None else None
    params = list(model.parameters()) + (list(proj.parameters()) if proj is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Yv = torch.as_tensor(yv, device=dev).long()
    best, state, bad = np.inf, None, 0
    n = len(Y)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            h, out = student_hidden(model, arch, X[idx], None if R is None else R[idx], S[idx])
            yb = Y[idx]
            has = yb >= 0
            terms = torch.zeros(len(idx), device=dev)
            if P is not None:
                if loss == "logit":
                    soft = (out[:, 1] - out[:, 0] - Zt[idx].clamp(-8, 8)).pow(2)
                else:
                    pt = torch.sigmoid(Zt[idx] / tau)
                    lq = torch.log_softmax(out / tau, 1)
                    soft = -(pt * lq[:, 1] + (1 - pt) * lq[:, 0]) * tau ** 2
                terms = torch.where(has, (1 - alpha) * soft, soft)
            if has.any():
                ce = F.cross_entropy(out, yb.clamp(min=0), reduction="none")
                terms = terms + torch.where(has, (alpha if P is not None else 1.0) * ce, torch.zeros_like(ce))
            l = terms.mean()
            if proj is not None:   # FitNets hint: reuse this batch's hidden layer (no extra rows in this mode)
                l = l + beta * F.mse_loss(proj(h), H[idx])
            opt.zero_grad()
            l.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            Xv, Rv, Sv, _ = D["val"]
            ok = Yv >= 0
            vl = sum(F.cross_entropy(student_hidden(model, arch, Xv[j:j + 200_000], None if Rv is None else Rv[j:j + 200_000],
                                                    Sv[j:j + 200_000])[1][ok[j:j + 200_000]],
                                     Yv[j:j + 200_000][ok[j:j + 200_000]], reduction="sum").item()
                     for j in range(0, len(Yv), 200_000)) / ok.sum().item()
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model.eval(), best


def evaluate(model, arch, D, labels=None):
    """Accuracy / AUC on test and oos (labels: optional dict split -> label array, -1 masked)."""
    from sklearn.metrics import roc_auc_score
    from compress.common import probs
    r = {}
    for k in ("val", "test", "oos"):
        if k not in D:
            continue
        p = probs(model, arch, D[k])
        y = D[k][3].cpu().numpy() if labels is None else labels[k]
        ok = y >= 0
        r[k] = dict(acc=float(((p[ok] > 0.5) == y[ok]).mean()), auc=float(roc_auc_score(y[ok], p[ok])))
    return r


def teachers_for(arch):
    p_lg = np.load(config.DATA_DIR / "teachers" / "lgbm_train_oof.npy")
    p_dl = np.load(config.DATA_DIR / "deeplob_itch" / "p_up_train_seed0.npy")
    return (p_lg, "lgbm") if arch == "mlp" else ((p_lg + p_dl) / 2, "ens")


def run(only=None):
    import torch
    from compress.common import load, probs
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "metrics.json"
    res = json.loads(path.read_text()) if path.exists() else {}

    def record(key, rows, **meta):
        acc = np.array([r["test"]["acc"] for r in rows])
        if path.exists():   # merge with what other stages wrote meanwhile (they share this file)
            res.update({k: v for k, v in json.loads(path.read_text()).items() if k not in res})
        res[key] = dict(runs=rows, test_acc=float(acc.mean()), test_min=float(acc.min()), test_max=float(acc.max()),
                        oos_acc=float(np.mean([r["oos"]["acc"] for r in rows])) if "oos" in rows[0] else None,
                        val_loss=float(np.mean([r["val_loss"] for r in rows])), **meta)
        path.write_text(json.dumps(res, indent=1))
        log(f"  {key:34s} test {res[key]['test_acc']:.4f} [{res[key]['test_min']:.4f}, {res[key]['test_max']:.4f}] "
            f"oos {res[key]['oos_acc']}")

    for arch in ("mlp", "raw_conv"):
        D, nf, ns = load(arch)
        y_tr, y_va = D["train"][3].cpu().numpy(), D["val"][3].cpu().numpy()
        p, tname = teachers_for(arch)
        want = lambda m: only is None or m in only  # noqa: E731
        log(f"== {arch} (teacher {tname}), {len(y_tr):,} training rows")

        if want("kd_tau"):   # standard KD (tau = 1) is the reference; tau chosen on validation
            for tau in (1.0, 2.0, 4.0):
                rows = []
                for s in SEEDS:
                    m, vl = fit(arch, D, y_tr, y_va, p, seed=s, tau=tau)
                    rows.append(dict(seed=s, val_loss=vl, **evaluate(m, arch, D)))
                record(f"{arch}/kd_tau{tau:g}", rows, method="kd_tau", tau=tau, teacher=tname)

        if want("logit"):
            rows = []
            for s in SEEDS:
                m, vl = fit(arch, D, y_tr, y_va, p, seed=s, loss="logit")
                rows.append(dict(seed=s, val_loss=vl, **evaluate(m, arch, D)))
            record(f"{arch}/logit", rows, method="logit", teacher=tname)

        if want("fitnets") and arch == "raw_conv":
            H = torch.from_numpy(np.load(DM / "hidden_train.npy").astype(np.float32))
            H = ((H - H.mean(0)) / (H.std(0) + 1e-6)).to(D["train"][0].device)
            for beta in (0.1, 1.0):
                rows = []
                for s in SEEDS:
                    m, vl = fit(arch, D, y_tr, y_va, p, seed=s, H=H, beta=beta)
                    rows.append(dict(seed=s, val_loss=vl, **evaluate(m, arch, D)))
                record(f"{arch}/fitnets_b{beta:g}", rows, method="fitnets", beta=beta, teacher=tname + "+deeplob_hidden")
            del H

        if want("born"):
            rows = []
            for s in SEEDS:
                g1, _ = fit(arch, D, y_tr, y_va, p, seed=s)
                p1 = probs(g1, arch, D["train"])                    # generation 1 becomes the teacher
                m, vl = fit(arch, D, y_tr, y_va, p1, seed=s + 100)
                rows.append(dict(seed=s, val_loss=vl, **evaluate(m, arch, D)))
            record(f"{arch}/born_again_g2", rows, method="born", teacher="generation 1")

        if want("extra") and (DM / "extra_deeplob.npy").exists():
            from compress.common import matrix
            tr = fe.load(config.SPLIT["train"], config.SYMBOLS)
            cols = [c for c in fe.feature_names(tr) if c != "sym"]
            _, mu, sd = matrix(tr, cols)
            ex = load_extra()
            dev = D["train"][0].device
            sidx = {v: i for i, v in enumerate(sorted(tr["sym"].unique().to_list()))}
            p_ex = np.load(DM / "extra_lgbm.npy")
            if arch != "mlp":
                p_ex = (p_ex + np.load(DM / "extra_deeplob.npy")) / 2
            extra = dict(X=torch.from_numpy(matrix(ex, cols, mu, sd)[0]).to(dev),
                         S=torch.tensor([sidx[v] for v in ex["sym"].to_list()], device=dev),
                         R=torch.from_numpy(np.load(DM / "extra_raw.npy").astype(np.float32)).to(dev) if arch != "mlp" else None,
                         p=p_ex.astype(np.float32))
            rows = []
            for s in SEEDS:
                m, vl = fit(arch, D, y_tr, y_va, p, seed=s, extra=extra)
                rows.append(dict(seed=s, val_loss=vl, **evaluate(m, arch, D)))
            record(f"{arch}/extra_data", rows, method="extra", teacher=tname, n_extra=int(len(p_ex)))
            del extra

        if want("latency") and (DM / f"yL{LATS[0]}_train.npy").exists():
            for L in LATS:
                yl = {k: np.load(DM / f"yL{L}_{k}.npy") for k in ("train", "val", "test", "oos")}
                pL = np.load(DM / f"lgbmL{L}_train_oof.npy")
                for arm in ("std", "direct_L", "kd_L_lgbm"):
                    rows = []
                    for s in SEEDS:
                        if arm == "std":
                            m, vl = fit(arch, D, y_tr, y_va, p, seed=s)
                        elif arm == "direct_L":
                            m, vl = fit(arch, D, yl["train"], yl["val"], None, seed=s)
                        else:
                            m, vl = fit(arch, D, yl["train"], yl["val"], pL, seed=s)
                        rows.append(dict(seed=s, val_loss=vl, **evaluate(m, arch, D, labels=yl)))
                    record(f"{arch}/latency{L:g}ms_{arm}", rows, method="latency", L_ms=L, arm=arm)

        if want("latency_deeplob") and (DM / "deeplobL1_train.npy").exists():
            L = 1.0
            yl = {k: np.load(DM / f"yL{L}_{k}.npy") for k in ("train", "val", "test", "oos")}
            pL = np.load(DM / f"lgbmL{L}_train_oof.npy")
            pD = np.load(DM / "deeplobL1_train.npy")
            teacher = pD if arch == "mlp" else (pD + pL) / 2
            rows = []
            for s in SEEDS:
                m, vl = fit(arch, D, yl["train"], yl["val"], teacher, seed=s)
                rows.append(dict(seed=s, val_loss=vl, **evaluate(m, arch, D, labels=yl)))
            record(f"{arch}/latency1ms_kd_L_deeplob", rows, method="latency", L_ms=L, arm="kd_L_deeplob")
        del D
        torch.mps.empty_cache() if torch.backends.mps.is_available() else None


def tree(threads=8):
    """Distil into a small tree ensemble: LightGBM, 15 leaves, early-stopped, hard vs soft labels."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    tr, va, te = (fe.load(config.SPLIT[k], config.SYMBOLS) for k in ("train", "val", "test"))
    oo = fe.load(OOS_DAYS, config.SYMBOLS)
    f = [c for c in fe.feature_names(tr) if c != "sym"] + ["sym"]
    p_lg = np.load(config.DATA_DIR / "teachers" / "lgbm_train_oof.npy")
    p_dl = np.load(config.DATA_DIR / "deeplob_itch" / "p_up_train_seed0.npy")
    y = tr["y_next"].to_numpy()
    path = OUT / "metrics.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for name, label in (("hard", y.astype(np.float64)), ("soft_ens", 0.5 * y + 0.5 * (p_lg + p_dl) / 2),
                        ("soft_deeplob", 0.5 * y + 0.5 * p_dl)):
        rows = []
        for s in SEEDS:
            params = dict(objective="cross_entropy", learning_rate=0.05, num_leaves=15, min_data_in_leaf=500,
                          feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=threads,
                          seed=s)
            dtr = lgb.Dataset(tr.select(f).to_pandas(), label, categorical_feature=["sym"])
            dva = lgb.Dataset(va.select(f).to_pandas(), va["y_next"].to_numpy().astype(np.float64), reference=dtr)
            m = lgb.train(params, dtr, 1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
            r = dict(seed=s, trees=m.best_iteration, val_loss=float(m.best_score["valid_0"]["cross_entropy"]))
            for k, df in (("test", te), ("oos", oo)):
                pp = m.predict(df.select(f).to_pandas(), num_iteration=m.best_iteration)
                yy = df["y_next"].to_numpy()
                r[k] = dict(acc=float(((pp > 0.5) == yy).mean()), auc=float(roc_auc_score(yy, pp)))
            rows.append(r)
        acc = np.array([r["test"]["acc"] for r in rows])
        res[f"tree15/{name}"] = dict(runs=rows, test_acc=float(acc.mean()), test_min=float(acc.min()),
                                     test_max=float(acc.max()), oos_acc=float(np.mean([r["oos"]["acc"] for r in rows])),
                                     val_loss=float(np.mean([r["val_loss"] for r in rows])), method="tree",
                                     trees=float(np.mean([r["trees"] for r in rows])))
        log(f"  tree15/{name}: test {acc.mean():.4f} oos {res[f'tree15/{name}']['oos_acc']:.4f} "
            f"trees {res[f'tree15/{name}']['trees']:.0f}")
    OUT.mkdir(parents=True, exist_ok=True)
    disk = json.loads(path.read_text()) if path.exists() else {}   # merge: other stages share this file
    disk.update({k: v for k, v in res.items() if k.startswith("tree15/")})
    path.write_text(json.dumps(disk, indent=1))


def deeplob_latency():
    """Retrain DeepLOB on y_L (L = 1 ms) with the same recipe as train_deeplob_itch.py; save its train-row P(up)."""
    import torch
    import torch.nn as nn
    from sklearn.metrics import accuracy_score
    import models.train_deeplob_itch as T
    L = 1.0
    lat_dir = DM / "features_latL1"
    for name in ("train", "val"):
        yl = np.load(DM / f"yL{L}_{name}.npy")
        off = 0
        for d in split_days(name):
            for s in config.SYMBOLS:
                f = pl.read_parquet(fe.OUT_DIR / d / f"{s}.parquet", columns=["ts", "y_next"])
                y = yl[off:off + f.height]
                off += f.height
                (lat_dir / d).mkdir(parents=True, exist_ok=True)   # undefined y_L (end of day) falls back to y_next
                f.with_columns(pl.Series("y_next", np.where(y >= 0, y, f["y_next"].to_numpy()).astype(np.int8))) \
                 .write_parquet(lat_dir / d / f"{s}.parquet")
    T.FEAT_DIR = lat_dir
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    prev = {}
    tr, va = T.Split(config.SPLIT["train"], prev), T.Split(config.SPLIT["val"], prev)
    net = T.DeepLOB(n_out=2, variant="paper").to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=0.01, eps=1.0)
    lossf = nn.CrossEntropyLoss()
    rng = np.random.default_rng(0)
    best, state, bad = -1.0, None, 0
    for ep in range(20):
        net.train()
        perm = rng.permutation(len(tr))
        for i in range(0, len(perm), 64):
            x, y = tr.batch(perm[i:i + 64], dev)
            opt.zero_grad()
            lossf(net(x), y).backward()
            opt.step()
        acc = accuracy_score(va.y, T.predict(net, va, dev) > 0.5)
        log(f"  DeepLOB-L ep{ep} val acc {acc:.4f}")
        if acc > best:
            best, bad, state = acc, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    net.load_state_dict(state)
    torch.save(state, DM / "deeplobL1.pt")
    np.save(DM / "deeplobL1_train.npy", T.predict(net, tr, dev).astype(np.float32))
    log("DeepLOB-L best val acc", best)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.loads((OUT / "metrics.json").read_text())
    ref = {"mlp": json.loads((config.RESULTS_DIR / "distill" / "metrics.json").read_text())["variants"]["direct"],
           "raw_conv": json.loads((config.RESULTS_DIR / "distill_raw" / "metrics.json").read_text())["raw_conv_direct"]}
    lines = ["# Distillation methods comparison", "",
             "Test accuracy (Dec 12), mean of 3 seeds [min, max]; untouched days (Dec 16-18, Jun 12) mean; validation loss "
             "used for selection. Latency rows are scored against y_L (the move after t + L).", "",
             "| Student | Method | Test acc | Untouched | Val loss |", "|---|---|---|---|---|"]
    for arch, name in (("mlp", "Small MLP"), ("raw_conv", "Tiny conv"), ("tree15", "Tree (15 leaves)")):
        if arch in ref:
            r = ref[arch]
            a = np.array([x["acc"] if "acc" in x else x["test"]["acc"] for x in r["runs"]])
            lines.append(f"| {name} | trained alone (no teacher) | {a.mean():.4f} | | |")
        for k, v in res.items():
            if k.startswith(arch + "/"):
                lines.append(f"| {name} | {k.split('/', 1)[1]} | {v['test_acc']:.4f} [{v['test_min']:.4f}, {v['test_max']:.4f}] "
                             f"| {v['oos_acc']:.4f} | {v['val_loss']:.5f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    log("wrote", OUT / "summary.md")
    # figure: accuracy gain over the standard KD reference (tau = 1), per student, non-latency methods
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), dpi=200)
    for ax, arch, title in ((axes[0], "mlp", "Small MLP (features only)"), (axes[1], "raw_conv", "Tiny conv (+ raw book)")):
        base = res.get(f"{arch}/kd_tau1")
        if not base:
            continue
        items = [(k.split("/", 1)[1], v) for k, v in res.items() if k.startswith(arch + "/") and "latency" not in k]
        items.sort(key=lambda kv: kv[1]["test_acc"])
        y = np.arange(len(items))
        d = [100 * (v["test_acc"] - base["test_acc"]) for _, v in items]
        lo = [100 * (v["test_acc"] - v["test_min"]) for _, v in items]
        hi = [100 * (v["test_max"] - v["test_acc"]) for _, v in items]
        cols = ["#1baf7a" if x > 0 else "#a3a29c" for x in d]
        ax.barh(y, d, color=cols, xerr=[lo, hi], ecolor="#52514e", capsize=2)
        ax.set_yticks(y, [k for k, _ in items], fontsize=8)
        ax.axvline(0, color="#52514e", lw=0.8)
        ax.set_xlabel("Test accuracy vs standard distillation (τ = 1), points", fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "distill_methods.png")
    log("wrote", OUT / "distill_methods.png")


if __name__ == "__main__":
    stage = sys.argv[1]
    arg = sys.argv[2:] or None
    {"prep_hidden": prep_hidden, "prep_extra_feats": prep_extra_feats, "prep_extra_lgbm": prep_extra_lgbm,
     "prep_extra_deeplob": prep_extra_deeplob, "prep_latency": prep_latency, "run": lambda: run(arg),
     "run_latency_deeplob": lambda: run(["latency_deeplob"]), "tree": tree, "deeplob_latency": deeplob_latency,
     "report": report}[stage]()
