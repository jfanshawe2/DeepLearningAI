"""Deep-learning diagnostics for the report (no retraining of the project models).

  calibration  reliability diagrams + expected calibration error (ECE) of the teachers and students: on the test day,
               on the untouched days, and for the teacher probabilities the students were actually distilled from
               (training rows: cross-fitted LightGBM, in-sample DeepLOB, their average)
  toy          why soft labels help when outcomes are noisy (bias-variance view): a known P(up | x) with a ~66%
               Bayes accuracy; the same small MLP trained on 0/1 labels vs on teacher probabilities (perfect, and
               over-confident) across training sizes, 30 repetitions each
  scaling      loss vs model size (narrow students trained from scratch, results/prune) and vs training data
               (1-3 days, results/learning_curve): power law L = L_inf + a * N^-alpha, i.e. how close we are to
               the noise floor
  errors       error analysis on the test + untouched days: accuracy by spread, time of day, stock, recent
               volatility, time to the next move; confusion matrix; accuracy vs confidence (selective prediction)

    python code/analysis/dl_diagnostics.py all    -> results/diagnostics/{metrics.json, *.png}
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(REPO / "code" / "sim"))
import config  # noqa: E402

OUT = config.RESULTS_DIR / "diagnostics"
NAMES = {"mlp_kd": "Feature MLP", "raw_conv": "Mini-DeepLOB", "lgbm": "LightGBM", "deeplob": "DeepLOB",
         "lgbm_oof": "LightGBM (cross-fitted, train)", "deeplob_train": "DeepLOB (in-sample, train)",
         "ens_train": "DeepLOB+LightGBM avg (train)"}
COL = {"mlp_kd": "#2a78d6", "raw_conv": "#eda100", "lgbm": "#3a9e6e", "deeplob": "#c2413b",
       "lgbm_oof": "#3a9e6e", "deeplob_train": "#c2413b", "ens_train": "#7d5cc6"}
MUTED = "#52514e"


def save(key, val):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "metrics.json"
    r = json.loads(p.read_text()) if p.exists() else {}
    r[key] = val
    p.write_text(json.dumps(r, indent=1))


def style(ax):
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def reliability(p, y, bins=15):
    """Equal-count bins: (mean predicted, observed frequency, count) and ECE."""
    o = np.argsort(p)
    chunks = np.array_split(o, bins)
    mp = np.array([p[c].mean() for c in chunks])
    fr = np.array([y[c].mean() for c in chunks])
    n = np.array([len(c) for c in chunks])
    return mp, fr, float(np.sum(n * np.abs(mp - fr)) / n.sum())


# ------------------------------------------------------------------------------------------------ calibration
def calibration():
    import pnl_backtest as pb
    res, curves = {}, {}
    for split in ("test", "oos"):
        rows, P = pb.split_data(split)
        y = rows["y_next"].to_numpy().astype(float)
        for m in ("mlp_kd", "raw_conv", "lgbm", "deeplob"):
            mp, fr, ece = reliability(P[m], y)
            res[f"{split}/{m}"] = dict(ece=ece, mean_p=float(P[m].mean()), base_rate=float(y.mean()),
                                       acc=float(((P[m] > 0.5) == y).mean()))
            curves[(split, m)] = (mp, fr)
    from data import features_event as fe
    ytr = fe.load(config.SPLIT["train"], config.SYMBOLS)["y_next"].to_numpy().astype(float)
    p_lg = np.load(config.DATA_DIR / "teachers" / "lgbm_train_oof.npy")
    p_dl = np.load(config.DATA_DIR / "deeplob_itch" / "p_up_train_seed0.npy")
    for k, p in (("lgbm_oof", p_lg), ("deeplob_train", p_dl), ("ens_train", (p_lg + p_dl) / 2)):
        mp, fr, ece = reliability(p, ytr)
        res[f"train/{k}"] = dict(ece=ece, acc=float(((p > 0.5) == ytr).mean()))
        curves[("train", k)] = (mp, fr)
    save("calibration", res)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200)
    for a, (title, keys) in zip(ax, (("(a) test day: deployed models", [("test", m) for m in ("mlp_kd", "raw_conv", "lgbm", "deeplob")]),
                                     ("(b) training rows: the soft labels distilled from", [("train", k) for k in ("lgbm_oof", "deeplob_train", "ens_train")]))):
        a.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
        for k in keys:
            mp, fr = curves[k]
            a.plot(mp, fr, "-o", ms=3, color=COL[k[1]], label=f"{NAMES[k[1]]} (ECE {res[f'{k[0]}/{k[1]}']['ece'] * 100:.2f} pts)")
        a.set_xlim(0.1, 0.9)
        a.set_ylim(0.1, 0.9)
        a.set_xlabel("predicted P(up)", fontsize=8.5, color=MUTED)
        a.set_ylabel("observed share of up-moves", fontsize=8.5, color=MUTED)
        a.set_title(title, loc="left", fontsize=10)
        a.legend(frameon=False, fontsize=7.5, loc="upper left")
        style(a)
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png")
    for k, v in res.items():
        print(f"calibration {k:22s} ECE {v['ece'] * 100:.2f} pts  acc {v['acc']:.4f}")


# ------------------------------------------------------------------------------------------------ toy
def toy(reps=30):
    import torch
    torch.set_num_threads(4)
    d, scale = 10, 0.55
    rng = np.random.default_rng(0)
    w = rng.normal(size=d)
    w *= scale / np.linalg.norm(w) * np.sqrt(d) / 2
    f = lambda X: 1 / (1 + np.exp(-(X @ w + 0.6 * np.sin(2 * X[:, 0]) * X[:, 1])))  # noqa: E731
    Xte = rng.normal(size=(100_000, d))
    pte = f(Xte)
    bayes = float(np.mean(np.maximum(pte, 1 - pte)))
    sizes = [200, 500, 1000, 2000, 5000, 10000, 20000]
    arms = {"0/1 labels": lambda p, y: y, "perfect teacher": lambda p, y: p,
            "over-confident teacher": lambda p, y: 1 / (1 + np.exp(-2.5 * np.log(p / (1 - p)))),
            "0.5 labels + 0.5 teacher": lambda p, y: 0.5 * y + 0.5 * p}
    res = {a: {n: [] for n in sizes} for a in arms}
    Xt = torch.tensor(Xte, dtype=torch.float32)
    for n in sizes:
        for r in range(reps):
            g = np.random.default_rng(1000 * n + r)
            X = g.normal(size=(n, d))
            p = f(X)
            y = (g.uniform(size=n) < p).astype(float)
            for a, tgt in arms.items():
                torch.manual_seed(r)
                net = torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
                opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
                Xb = torch.tensor(X, dtype=torch.float32)
                T = torch.tensor(tgt(p, y), dtype=torch.float32)
                for _ in range(300):
                    opt.zero_grad()
                    torch.nn.functional.binary_cross_entropy_with_logits(net(Xb).squeeze(1), T).backward()
                    opt.step()
                with torch.no_grad():
                    q = torch.sigmoid(net(Xt).squeeze(1)).numpy()
                acc = float(np.mean(np.where(q > 0.5, pte, 1 - pte)))       # expected accuracy vs true P
                res[a][n].append(acc)
    out = {"bayes_acc": bayes, "sizes": sizes,
           "acc": {a: {str(n): [float(np.mean(v[n])), float(np.std(v[n]))] for n in sizes} for a, v in res.items()}}
    save("toy", out)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    cols = {"0/1 labels": MUTED, "perfect teacher": "#2a78d6", "over-confident teacher": "#c2413b",
            "0.5 labels + 0.5 teacher": "#eda100"}
    for a in arms:
        m = np.array([out["acc"][a][str(n)][0] for n in sizes]) * 100
        s = np.array([out["acc"][a][str(n)][1] for n in sizes]) * 100
        ax.plot(sizes, m, "-o", ms=3.5, color=cols[a], label=a)
        ax.fill_between(sizes, m - s, m + s, color=cols[a], alpha=0.12, lw=0)
    ax.axhline(bayes * 100, color=MUTED, lw=0.8, ls="--", label=f"best possible ({bayes * 100:.1f}%)")
    ax.set_xscale("log")
    ax.set_xlabel("training examples", fontsize=8.5, color=MUTED)
    ax.set_ylabel("expected test accuracy (%)", fontsize=8.5, color=MUTED)
    ax.set_title("Toy: soft labels help most when data are scarce", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "toy.png")
    print(f"toy: Bayes acc {bayes:.4f}")
    for a in arms:
        print(f"  {a:26s} " + " ".join(f"{n}:{out['acc'][a][str(n)][0]:.4f}" for n in sizes))


# ------------------------------------------------------------------------------------------------ scaling
def powerlaw(N, L):
    """Fit L = L_inf + a * N^-alpha by a grid over L_inf (log-linear fit for the rest)."""
    N, L = np.asarray(N, float), np.asarray(L, float)
    best = None
    for Linf in np.linspace(L.min() - 0.03, L.min() - 1e-5, 600):
        y = np.log(L - Linf)
        s, b = np.polyfit(np.log(N), y, 1)
        err = np.sum((np.exp(b + s * np.log(N)) + Linf - L) ** 2)
        if best is None or err < best[0]:
            best = (err, Linf, np.exp(b), -s)
    return dict(L_inf=float(best[1]), a=float(best[2]), alpha=float(best[3]))


def scaling():
    out = {}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), dpi=200)
    for arch, col, name in (("mlp", "#2a78d6", "Feature MLP"), ("raw_conv", "#eda100", "Mini-DeepLOB")):
        p = json.loads((config.RESULTS_DIR / "prune" / f"{arch}.json").read_text())
        runs = p["runs"].values()
        total = None
        pts = {}
        for r in runs:
            for row in r["narrow_scratch"]:
                pts.setdefault(round(row["sparsity"], 4), []).append(row["val_loss"])
            pts.setdefault(0.0, []).append(r["dense"]["val_loss"])
        total = 4544 if arch == "mlp" else 8288
        N = np.array([(1 - s) * total for s in sorted(pts)])
        L = np.array([np.mean(pts[s]) for s in sorted(pts)])
        fit = powerlaw(N, L)
        out[f"size/{arch}"] = dict(N=N.tolist(), val_loss=L.tolist(), **fit)
        ax[0].scatter(N, L, color=col, s=14, label=name)
        g = np.logspace(np.log10(N.min()), np.log10(N.max() * 30), 100)
        flat = fit["alpha"] > 0.4      # the floor is only identified once the curve bends
        ax[0].plot(g, fit["L_inf"] + fit["a"] * g ** -fit["alpha"], color=col, lw=1,
                   label=f"fit: floor {fit['L_inf']:.4f}, α = {fit['alpha']:.2f}" if flat else "fit: still falling (floor not identified)")
        if flat:
            ax[0].axhline(fit["L_inf"], color=col, lw=0.6, ls=":")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("weights (narrow students trained from scratch)", fontsize=8.5, color=MUTED)
    ax[0].set_ylabel("validation log-loss", fontsize=8.5, color=MUTED)
    ax[0].set_title("(a) loss vs model size", loc="left", fontsize=10)
    ax[0].legend(frameon=False, fontsize=7)
    lc = json.loads((config.RESULTS_DIR / "learning_curve" / "event.json").read_text())
    for m, col, name in (("mlp_small", "#2a78d6", "Feature MLP (direct)"), ("mlp_large", "#7d5cc6", "large MLP (direct)"),
                         ("lgbm", "#3a9e6e", "LightGBM"), ("logreg", MUTED, "logistic regression")):
        n = [lc[k]["n_train"] for k in sorted(lc)]
        L = [lc[k][m]["logloss"] for k in sorted(lc)]
        out[f"data/{m}"] = dict(n_train=n, test_logloss=L)
        ax[1].plot(n, L, "-o", ms=4, color=col, label=name)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("training rows (1, 2, 3 days)", fontsize=8.5, color=MUTED)
    ax[1].set_ylabel("test log-loss", fontsize=8.5, color=MUTED)
    ax[1].set_title("(b) loss vs training data", loc="left", fontsize=10)
    ax[1].legend(frameon=False, fontsize=7)
    for a in ax:
        style(a)
    fig.tight_layout()
    fig.savefig(OUT / "scaling.png")
    save("scaling", out)
    for k, v in out.items():
        if k.startswith("size"):
            print(f"scaling {k}: floor {v['L_inf']:.4f}, alpha {v['alpha']:.3f}, a {v['a']:.3f}; observed {v['val_loss'][0]:.4f} at N={v['N'][0]:.0f}")


# ------------------------------------------------------------------------------------------------ errors
def errors():
    import polars as pl
    import pnl_backtest as pb
    from data import features_event as fe
    res = {}
    cols = ("sym", "spread", "tod", "absmove_10s", "dt_next_ms", "y_next")
    models = ("mlp_kd", "raw_conv", "lgbm", "deeplob")
    acc_ = {c: [] for c in cols + models}
    for split, days in (("test", config.SPLIT["test"]), ("oos", pb.OOS_DAYS)):
        rows, P = pb.split_data(split)
        for day in days:            # one day at a time keeps memory small
            for sym in config.SYMBOLS:
                df = pl.read_parquet(fe.OUT_DIR / day / f"{sym}.parquet", columns=list(cols))
                for c in cols:
                    acc_[c].append(df[c].to_numpy())
        for m in models:
            acc_[m].append(P[m])
        print("errors: loaded", split, rows.height, flush=True)
    d = {c: np.concatenate(v) for c, v in acc_.items()}
    assert all(len(v) == len(d["y_next"]) for v in d.values())
    print("errors: rows", len(d["y_next"]), flush=True)
    y = d["y_next"]
    sym_names = {config.CANDIDATES.index(s): s for s in config.SYMBOLS}
    groups = {
        "stock": d["sym"].astype(int),
        "spread": np.where(d["spread"] <= 1, 0, np.where(d["spread"] <= 2, 1, 2)),
        "time of day": np.minimum((d["tod"] * 6.5).astype(int), 6),
        "volatility (10 s)": np.searchsorted(np.quantile(d["absmove_10s"], [1 / 3, 2 / 3]), d["absmove_10s"]),
        "time to next move": np.searchsorted([1.0, 10.0, 100.0], d["dt_next_ms"]),
    }
    labels = {"stock": lambda g: sym_names[g], "spread": lambda g: ["1 tick", "2 ticks", "3+ ticks"][g],
              "time of day": lambda g: f"{9.5 + g:.1f}h".replace(".5h", ":30").replace(".0h", ":00"),
              "volatility (10 s)": lambda g: ["calm", "medium", "volatile"][g],
              "time to next move": lambda g: ["< 1 ms", "1-10 ms", "10-100 ms", "> 100 ms"][g]}
    print("errors: groups built", flush=True)
    for gname, gv in groups.items():
        print("  group", gname, np.unique(gv)[:10], flush=True)
        res[gname] = {}
        for g in np.unique(gv):
            mk = gv == g
            res[gname][labels[gname](int(g))] = dict(share=float(mk.mean()), **{
                m: float(((d[m][mk] > 0.5) == y[mk]).mean()) for m in models})
    conf = {}
    for m in models:
        pr = (d[m] > 0.5).astype(int)
        tp, fn = int(((y == 1) & (pr == 1)).sum()), int(((y == 1) & (pr == 0)).sum())
        fp, tn = int(((y == 0) & (pr == 1)).sum()), int(((y == 0) & (pr == 0)).sum())
        conf[m] = dict(tp=tp, fn=fn, fp=fp, tn=tn, precision_up=tp / (tp + fp), recall_up=tp / (tp + fn),
                       precision_down=tn / (tn + fn), recall_down=tn / (tn + fp))
    res["confusion"] = conf
    sel = {}
    for m in models:
        c = np.abs(d[m] - 0.5)
        sel[m] = {f"{t:.2f}": dict(coverage=float((c > t).mean()),
                                   acc=float(((d[m][c > t] > 0.5) == y[c > t]).mean())) for t in (0, 0.05, 0.1, 0.2, 0.3)}
    res["selective"] = sel
    save("errors", res)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), dpi=200)
    for a, gname in zip(ax[:2], ("time to next move", "spread")):
        keys = list(res[gname])
        x = np.arange(len(keys))
        for j, m in enumerate(models):
            a.bar(x + (j - 1.5) * 0.2, [100 * res[gname][k][m] for k in keys], 0.19, color=COL[m], label=NAMES[m])
        a.set_xticks(x, [f"{k}\n({100 * res[gname][k]['share']:.0f}% of rows)" for k in keys], fontsize=7.5)
        a.set_ylim(50, max(100 * res[gname][k][m] for k in keys for m in models) + 3)
        a.set_ylabel("accuracy (%)", fontsize=8.5, color=MUTED)
        a.set_title(f"({'a' if gname.startswith('time') else 'b'}) accuracy by {gname}", loc="left", fontsize=10)
        style(a)
    ax[0].legend(frameon=False, fontsize=7.5)
    for m in models:
        ts = sorted(sel[m])
        ax[2].plot([100 * sel[m][t]["coverage"] for t in ts], [100 * sel[m][t]["acc"] for t in ts], "-o", ms=3.5,
                   color=COL[m], label=NAMES[m])
    ax[2].invert_xaxis()
    ax[2].set_xlabel("share of rows the model acts on (|P(up) - 0.5| > θ)", fontsize=8.5, color=MUTED)
    ax[2].set_ylabel("accuracy on those rows (%)", fontsize=8.5, color=MUTED)
    ax[2].set_title("(c) acting only when confident", loc="left", fontsize=10)
    style(ax[2])
    fig.tight_layout()
    fig.savefig(OUT / "errors.png")
    for gname in groups:
        print(gname, {k: (round(v["share"], 3), round(v["raw_conv"], 4), round(v["deeplob"], 4)) for k, v in res[gname].items()})
    print("confusion", {m: {k: round(v, 4) if isinstance(v, float) else v for k, v in c.items()} for m, c in conf.items()})
    print("selective raw_conv", sel["raw_conv"])


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("calibration", calibration), ("toy", toy), ("scaling", scaling), ("errors", errors)):
        if st in (name, "all"):
            fn()
