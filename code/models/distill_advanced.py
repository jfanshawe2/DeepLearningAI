"""Distillation x compression, the binary dark-knowledge question, and which weights carry the accuracy.

Stages
  weights   no training. Which inputs / weights matter in the trained distilled students (dense, best variant):
            (a) share of first-layer weight mass and survival under one-shot 80% magnitude pruning, per input
            feature; for Mini-DeepLOB also per raw-book level / field / time lag (conv.0);
            (b) permutation importance on the validation day (accuracy and log-loss change when one input
            group is shuffled across rows);
            (c) "super weights" (Yu et al. 2024): zero the k largest-|w| weights vs k random weights.
  prune_kd  Minitron-style prune-then-distil (Sreenivas et al. / Muralidharan et al., NVIDIA 2024): one-shot
            structured pruning of the trained dense student to 50 / 30 / 15% of hidden units, then a short
            fine-tune (8 epochs, lr 3e-4) on one of three targets:
              hard     true labels only
              teacher  the student's original distillation target (0.5 labels + 0.5 LightGBM / DeepLOB+LightGBM)
              self     pure distillation from the UNPRUNED student's own probabilities (the Minitron recipe)
  qat_kd    quantisation-aware distillation (Polino et al. 2018, Kim et al. 2019 QKD): int8 and int4 QAT of the
            dense student, 5 epochs at lr 1e-4, same three targets; the first-layer clip percentile is chosen on
            validation per bit width (as in quant.py --scheme clip). int4 is an accuracy experiment only.
  prep3     CPU. A 3-class label (down / flat / up of the mid 20 book updates ahead, the DeepLOB-style event
            horizon; ~38/24/38%) for every row, and a cross-fitted 3-class LightGBM teacher on the training days
            (+ a model on all 3 days for the teacher's own val / test / untouched accuracy).
  run3      The binary-vs-3-class test. Same rows, same horizon, same teacher, two tasks:
              3class   down / flat / up, teacher = the 3-class LightGBM probabilities
              binary   up vs down on the rows that move, teacher P(up | move) = p_up / (p_up + p_down)
            Arms: direct (labels only), KD at tau 1 / 2 / 4 (alpha 0.5), logit matching. If output distillation is
            weak because a binary soft label is a single number, temperature and logit matching should help more in
            the 3-class task than in the binary one.
  report    tables -> results/distill_advanced/summary.md (+ metrics.json, written by every stage)

All selection on the validation day (Dec 11); 3 seeds; test (Dec 12) and untouched days reported.

    python code/models/distill_advanced.py weights
    python code/models/distill_advanced.py prune_kd
    python code/models/distill_advanced.py qat_kd
    python code/models/distill_advanced.py prep3        # separate process (torch / lightgbm libomp clash)
    python code/models/distill_advanced.py run3
    python code/models/distill_advanced.py report
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

OUT = config.RESULTS_DIR / "distill_advanced"
DA = config.DATA_DIR / "distill_advanced"
SEEDS = [0, 1, 2]
ARCHS = ["mlp", "raw_conv"]
K3 = 20                      # 3-class horizon in book updates
OOS_DAYS = ["2025-12-16", "2025-12-17", "2025-12-18", "2026-06-12"]
SMOKE = bool(__import__("os").environ.get("SMOKE"))   # 1 seed, 1 epoch, results in results/distill_advanced/smoke
if SMOKE:
    OUT, SEEDS = OUT / "smoke", [0]
EP = (lambda n: 1) if SMOKE else (lambda n: n)
FIELDS = ["ask price", "ask size", "bid price", "bid size"]   # raw-window channel c: level c // 4 + 1, field c % 4


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(key, value):
    """Merge one result into metrics.json (stages may run in parallel)."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "metrics.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    res[key] = value
    path.write_text(json.dumps(res, indent=1))


def split_days(name):
    return {"train": config.SPLIT["train"], "val": config.SPLIT["val"], "test": config.SPLIT["test"], "oos": OOS_DAYS}[name]


def feature_names():
    from data import features_event as fe
    df = fe.load(config.SPLIT["val"][:1], config.SYMBOLS[:1])
    return [c for c in fe.feature_names(df) if c != "sym"]


def dense_student(arch, D, nf, ns):
    from compress.common import DEV
    from compress.quant import load_student
    m, desc = load_student(arch, nf, ns)
    return m.to(DEV).eval(), desc


def targets(arch, D, fm):
    import torch
    import torch.nn.functional as F
    from compress.common import kd_target, probs
    Y = D["train"][3]
    p = torch.from_numpy(probs(fm, arch, D["train"])).to(Y.device)
    return {"hard": F.one_hot(Y, 2).float(), "teacher": kd_target(arch, Y)[0], "self": torch.stack([1 - p, p], 1)}


def summarise(rows):
    acc = np.array([r["test"]["acc"] for r in rows])
    out = dict(runs=rows, test_acc=float(acc.mean()), test_min=float(acc.min()), test_max=float(acc.max()),
               val_loss=float(np.mean([r["val_loss"] for r in rows])))
    if "oos" in rows[0]:
        out["oos_acc"] = float(np.mean([r["oos"]["acc"] for r in rows]))
    return out


# ------------------------------------------------------------------------------------------------ weights (no training)
def weights():
    import torch
    import torch.nn.functional as F
    from compress.common import fwd, load, prunable
    names = feature_names()
    for arch in ARCHS:
        D, nf, ns = load(arch, with_oos=False)
        fm, desc = dense_student(arch, D, nf, ns)
        res = {"model": desc}
        W0 = fm.net[0].weight.detach().abs().cpu().numpy()          # (64, in)
        # (a) first-layer mass and survival under one-shot 80% magnitude pruning (per layer, as in prune.py)
        keep = {}
        for n, p in prunable(fm):
            a = p.detach().abs().flatten()
            thr = torch.kthvalue(a.cpu(), int(0.8 * len(a))).values.item()
            keep[n] = (p.detach().abs() > thr).float().cpu().numpy()
        k0 = keep["net.0.weight"]
        n_conv = 0 if arch == "mlp" else fm.conv[2].out_channels * (10 - 4)
        groups = {f: [i] for i, f in enumerate(names)}
        if n_conv:
            groups["raw window (conv features)"] = list(range(nf, nf + n_conv))
        groups["symbol embedding"] = list(range(nf + n_conv, W0.shape[1]))
        tot, surv = W0.sum(), k0.sum()
        res["first_layer"] = {g: dict(mass_share=float(W0[:, c].sum() / tot), survive_share=float(k0[:, c].sum() / surv),
                                      survive_rate=float(k0[:, c].mean()), n_cols=len(c)) for g, c in groups.items()}
        if arch == "raw_conv":   # conv.0: (8 out, 20 in = 5 levels x 4 fields, 3 taps)
            Wc = fm.conv[0].weight.detach().abs().cpu().numpy()
            kc = keep["conv.0.weight"]
            res["conv_level"] = {f"level {l + 1}": dict(mass_share=float(Wc[:, 4 * l:4 * l + 4].sum() / Wc.sum()),
                                                        survive_rate=float(kc[:, 4 * l:4 * l + 4].mean())) for l in range(5)}
            res["conv_field"] = {FIELDS[f]: dict(mass_share=float(Wc[:, f::4].sum() / Wc.sum()),
                                                 survive_rate=float(kc[:, f::4].mean())) for f in range(4)}
        # (b) permutation importance on the validation day
        X, R, S, Y = D["val"]
        g = torch.Generator(device="cpu").manual_seed(0)
        perm = torch.randperm(len(Y), generator=g).to(Y.device)

        @torch.no_grad()
        def evaluate(Xv, Rv):
            out = torch.cat([fwd(fm, arch, Xv[i:i + 200_000], None if Rv is None else Rv[i:i + 200_000],
                                 S[i:i + 200_000]) for i in range(0, len(Y), 200_000)])
            return float((out.argmax(1) == Y).float().mean()), float(F.cross_entropy(out, Y))
        base_acc, base_ll = evaluate(X, R)
        pi = {}
        for i, f in enumerate(names):
            Xp = X.clone()
            Xp[:, i] = X[perm, i]
            a, l = evaluate(Xp, R)
            pi[f] = dict(acc_drop=base_acc - a, logloss_up=l - base_ll)
        if arch == "raw_conv":
            for lvl in range(5):
                Rp = R.clone()
                Rp[:, :, 4 * lvl:4 * lvl + 4] = R[perm][:, :, 4 * lvl:4 * lvl + 4]
                a, l = evaluate(X, Rp)
                pi[f"raw level {lvl + 1}"] = dict(acc_drop=base_acc - a, logloss_up=l - base_ll)
            for t in range(10):
                Rp = R.clone()
                Rp[:, t] = R[perm][:, t]
                a, l = evaluate(X, Rp)
                pi[f"raw update t-{9 - t}"] = dict(acc_drop=base_acc - a, logloss_up=l - base_ll)
            Rp = R[perm]
            a, l = evaluate(X, Rp)
            pi["raw window (all)"] = dict(acc_drop=base_acc - a, logloss_up=l - base_ll)
        res["val_base"] = dict(acc=base_acc, logloss=base_ll)
        res["permutation"] = pi
        # (c) super weights: zero the k largest |w| (over all prunable weights) vs k random ones
        params = [(n, p) for n, p in prunable(fm)]
        flat = torch.cat([p.detach().abs().flatten() for _, p in params])
        sizes = [p.numel() for _, p in params]
        offs = np.cumsum([0] + sizes)
        sd0 = {k: v.clone() for k, v in fm.state_dict().items()}

        def zero(idx):
            fm.load_state_dict(sd0)
            with torch.no_grad():
                for j, (n, p) in enumerate(params):
                    loc = idx[(idx >= offs[j]) & (idx < offs[j + 1])] - offs[j]
                    if len(loc):
                        p.view(-1)[torch.as_tensor(loc, device=p.device)] = 0
            return evaluate(X, R)
        order = torch.argsort(flat, descending=True).cpu().numpy()
        sw = {}
        rng = np.random.default_rng(0)
        for k in (1, 3, 10, 30, 100, 300):
            a, l = zero(order[:k])
            rnd = [zero(rng.choice(len(flat), k, replace=False)) for _ in range(5)]
            sw[str(k)] = dict(top_acc=a, top_logloss=l, rand_acc=float(np.mean([x[0] for x in rnd])),
                              rand_logloss=float(np.mean([x[1] for x in rnd])))
        fm.load_state_dict(sd0)
        top = []
        for i in order[:10]:
            j = int(np.searchsorted(offs, i, side="right") - 1)
            n, p = params[j]
            pos = np.unravel_index(int(i - offs[j]), tuple(p.shape))
            col = pos[1] if p.dim() >= 2 else None
            what = names[col] if (n == "net.0.weight" and col < nf) else (
                f"level {col // 4 + 1} {FIELDS[col % 4]}, tap {pos[2]}" if n == "conv.0.weight" else "")
            top.append(dict(layer=n, index=[int(x) for x in pos], abs_w=float(flat[i]), input=what))
        res["super_weights"] = dict(total_weights=int(len(flat)), curve=sw, top10=top)
        save(f"weights/{arch}", res)
        log(f"weights {arch}: val acc {base_acc:.4f}; top-1 weight zeroed -> {sw['1']['top_acc']:.4f}, "
            f"top-10 -> {sw['10']['top_acc']:.4f} (random 10 -> {sw['10']['rand_acc']:.4f})")
        top_pi = sorted(pi.items(), key=lambda kv: -kv[1]["logloss_up"])[:8]
        log("  permutation (log-loss up): " + ", ".join(f"{k} {v['logloss_up']:.4f}" for k, v in top_pi))


# ------------------------------------------------------------------------------------------------ prune -> distil
def prune_kd():
    import compress.prune as PR
    from compress.common import apply_masks, load, prunable, scores, train
    for arch in ARCHS:
        D, nf, ns = load(arch)
        fm, desc = dense_student(arch, D, nf, ns)
        tg = targets(arch, D, fm)
        save(f"prune_kd/{arch}/dense", dict(model=desc, **scores(fm, arch, D)))
        total = sum(p.numel() for _, p in prunable(fm))
        for keep in ((0.5,) if SMOKE else (0.5, 0.3, 0.15)):
            PR.RATE = 1 - keep
            full = {n: torch_ones(p) for n, p in prunable(fm)}
            units = [list(range(fm.state_dict()[wn].shape[0])) for wn, _, _ in PR.unit_layers(arch, fm)]
            masks = PR.prune_structured(fm, full, arch, units)
            widths = [len(u) for u in units]
            alive = sum(int(masks[n].sum()) for n, _ in prunable(fm))
            m0 = copy.deepcopy(fm)
            apply_masks(m0, masks)
            save(f"prune_kd/{arch}/keep{keep}/no_finetune", dict(widths=widths, weights_kept=alive / total, **scores(m0, arch, D)))
            for tname in ("hard", "teacher", "self"):
                rows = []
                for s in SEEDS:
                    m = copy.deepcopy(fm)
                    train(m, arch, D, tg[tname], masks=masks, epochs=EP(8), lr=3e-4, patience=3, seed=s)
                    rows.append(dict(seed=s, **scores(m, arch, D)))
                r = summarise(rows)
                save(f"prune_kd/{arch}/keep{keep}/{tname}", dict(widths=widths, weights_kept=alive / total, **r))
                log(f"prune_kd {arch} keep {keep} {widths} ({alive / total:.0%} of weights) {tname:8s}: "
                    f"test {r['test_acc']:.4f} [{r['test_min']:.4f}, {r['test_max']:.4f}] oos {r.get('oos_acc', float('nan')):.4f}")


def torch_ones(p):
    import torch
    return torch.ones_like(p)


# ------------------------------------------------------------------------------------------------ QAT + distillation
def qat_kd():
    import compress.quant as Q
    from compress.common import load, scores, train, val_loss
    grid = [0.9999, 0.999, 0.995, 0.99, 0.98, 0.95, 0.9]
    for arch in ARCHS:
        D, nf, ns = load(arch)
        fm, desc = dense_student(arch, D, nf, ns)
        tg = targets(arch, D, fm)
        save(f"qat_kd/{arch}/float", dict(model=desc, **scores(fm, arch, D)))
        for bits, qmax in ((8, 127), (4, 7)):
            Q.QMAX = qmax
            vl = {p_: val_loss(Q.calibrate(Q.wrap(fm, arch, first_pct=p_), arch, D).eval(), arch, D["val"]) for p_ in grid}
            pct = min(vl, key=vl.get)
            ptq = Q.calibrate(Q.wrap(fm, arch, first_pct=pct), arch, D).eval()
            save(f"qat_kd/{arch}/int{bits}/ptq", dict(clip_pct=pct, **scores(ptq, arch, D)))
            log(f"qat_kd {arch} int{bits}: clip pct {pct}, PTQ test {scores(ptq, arch, D)['test']['acc']:.4f}")
            for tname in ("hard", "teacher", "self"):
                rows = []
                for s in SEEDS:
                    q = Q.calibrate(Q.wrap(fm, arch, first_pct=pct), arch, D)
                    train(q, arch, D, tg[tname], epochs=EP(5), lr=1e-4, patience=2, seed=s)
                    rows.append(dict(seed=s, **scores(q.eval(), arch, D)))
                r = summarise(rows)
                save(f"qat_kd/{arch}/int{bits}/{tname}", dict(clip_pct=pct, **r))
                log(f"qat_kd {arch} int{bits} {tname:8s}: test {r['test_acc']:.4f} [{r['test_min']:.4f}, "
                    f"{r['test_max']:.4f}] oos {r.get('oos_acc', float('nan')):.4f}")
        Q.QMAX = 127


# ------------------------------------------------------------------------------------------------ 3-class
def y3_labels(days):
    """0 down / 1 flat / 2 up of the mid K3 book updates after t, per feature row (fe.load order); -1 at the end."""
    import polars as pl
    from data import features_event as fe
    out = []
    for d in days:
        for s in config.SYMBOLS:
            ts = pl.read_parquet(fe.OUT_DIR / d / f"{s}.parquet", columns=["ts"])["ts"].to_numpy()
            b = pl.read_parquet(config.DATA_DIR / "book_events" / d / f"{s}.parquet", columns=["ts", "bp1", "ap1"])
            b = b.unique("ts", keep="last", maintain_order=True)
            tb = b["ts"].to_numpy()
            mid = (b["bp1"].to_numpy().astype(np.float64) + b["ap1"].to_numpy()) / 2
            k0 = np.searchsorted(tb, ts, side="right") - 1
            k1 = k0 + K3
            ok = k1 < len(mid)
            dm = mid[np.minimum(k1, len(mid) - 1)] - mid[k0]
            out.append(np.where(ok, np.sign(dm).astype(np.int8) + 1, -1).astype(np.int8))
    return np.concatenate(out)


def prep3(threads=6):
    import lightgbm as lgb
    import polars as pl
    from data import features_event as fe
    from models.distill import LGB_PARAMS
    DA.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test", "oos"):
        y = y3_labels(split_days(name))
        n = fe.load(split_days(name), config.SYMBOLS).height
        assert len(y) == n, (name, len(y), n)
        np.save(DA / f"y3_{name}.npy", y)
        v = y[y >= 0]
        log(f"y3 {name}: {len(y):,} rows, undefined {(y < 0).mean():.4f}, down/flat/up "
            f"{(v == 0).mean():.3f}/{(v == 1).mean():.3f}/{(v == 2).mean():.3f}")
    params = dict(LGB_PARAMS, objective="multiclass", num_class=3, num_threads=threads)
    days = config.SPLIT["train"]
    parts = [fe.load([d], config.SYMBOLS) for d in days]
    f = [c for c in fe.feature_names(parts[0]) if c != "sym"] + ["sym"]
    y = np.load(DA / "y3_train.npy")
    sizes = np.cumsum([0] + [p.height for p in parts])
    oof = np.zeros((sizes[-1], 3), np.float32)
    for i in range(len(days)):
        idx = np.concatenate([np.arange(sizes[j], sizes[j + 1]) for j in range(len(days)) if j != i])
        tr = pl.concat([p for j, p in enumerate(parts) if j != i]).select(f).to_pandas()
        keep = y[idx] >= 0
        m = lgb.train(params, lgb.Dataset(tr[keep], y[idx][keep], categorical_feature=["sym"]), 386)
        oof[sizes[i]:sizes[i + 1]] = m.predict(parts[i].select(f).to_pandas())
        log(f"3-class teacher fold {days[i]} done")
    np.save(DA / "lgbm3_train_oof.npy", oof)
    tr = pl.concat(parts).select(f).to_pandas()
    keep = y >= 0
    m = lgb.train(params, lgb.Dataset(tr[keep], y[keep], categorical_feature=["sym"]), 386)
    rep = {}
    for name in ("val", "test", "oos"):
        P = m.predict(fe.load(split_days(name), config.SYMBOLS).select(f).to_pandas()).astype(np.float32)
        np.save(DA / f"lgbm3_{name}.npy", P)
        yy = np.load(DA / f"y3_{name}.npy")
        ok = yy >= 0
        mv = ok & (yy != 1)
        pb = P[:, 2] / (P[:, 0] + P[:, 2])
        rep[name] = dict(acc3=float((P[ok].argmax(1) == yy[ok]).mean()),
                         acc_binary=float(((pb[mv] > 0.5) == (yy[mv] == 2)).mean()))
        log(f"3-class teacher {name}: 3-class acc {rep[name]['acc3']:.4f}, binary (moving rows) acc {rep[name]['acc_binary']:.4f}")
    (DA / "teacher3_scores.json").write_text(json.dumps(rep, indent=1))
    (DA / "PREP3_DONE").touch()


def make_c(arch, nf, ns, C):
    from compress.common import DEV
    from models.mlp import MLP
    from models.students import RawConv
    m = MLP(nf, [64, 32], ns, n_out=C) if arch == "mlp" else RawConv(nf, ns, n_out=C)
    return m.to(DEV)


def fit_c(arch, D, idx_tr, y_tr, P_tr, y_val, C, seed, alpha=0.5, tau=1.0, loss="kd", epochs=20, patience=3,
          bs=4096, lr=1e-3):
    """C-class student on training rows idx_tr (labels y_tr, teacher probabilities P_tr (n, C) or None); early
    stopping on validation cross-entropy over rows with y_val >= 0."""
    import torch
    import torch.nn.functional as F
    from compress.common import fwd
    X, R, S, _ = D["train"]
    dev = X.device
    torch.manual_seed(seed)
    model = make_c(arch, X.shape[1], int(S.max()) + 1, C)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    I = torch.as_tensor(idx_tr, device=dev)
    Y = torch.as_tensor(y_tr, device=dev).long()
    LP = None if P_tr is None else torch.log(torch.as_tensor(P_tr, device=dev).clamp(1e-4, 1))
    Xv, Rv, Sv, _ = D["val"]
    Yv = torch.as_tensor(y_val, device=dev).long()
    okv = torch.nonzero(Yv >= 0).flatten()
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(I), device=dev)
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]
            rows = I[j]
            out = fwd(model, arch, X[rows], None if R is None else R[rows], S[rows])
            ce = F.cross_entropy(out, Y[j])
            if LP is None:
                l = ce
            elif loss == "logit":
                zt = LP[j] - LP[j].mean(1, keepdim=True)
                zs = out - out.mean(1, keepdim=True)
                l = alpha * ce + (1 - alpha) * (zs - zt).pow(2).sum(1).mean()
            else:
                pt = torch.softmax(LP[j] / tau, 1)
                soft = -(pt * torch.log_softmax(out / tau, 1)).sum(1).mean() * tau ** 2
                l = alpha * ce + (1 - alpha) * soft
            opt.zero_grad()
            l.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = 0.0
            for i in range(0, len(okv), 200_000):
                r_ = okv[i:i + 200_000]
                vl += F.cross_entropy(fwd(model, arch, Xv[r_], None if Rv is None else Rv[r_], Sv[r_]), Yv[r_],
                                      reduction="sum").item()
            vl /= len(okv)
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model.eval(), best


def eval_c(model, arch, D, labels):
    import torch
    import torch.nn.functional as F
    from compress.common import fwd
    r = {}
    for k in ("test", "oos"):
        if k not in D:
            continue
        X, R, S, _ = D[k]
        y = torch.as_tensor(labels[k], device=X.device).long()
        ok = torch.nonzero(y >= 0).flatten()
        with torch.no_grad():
            out = torch.cat([fwd(model, arch, X[ok[i:i + 200_000]], None if R is None else R[ok[i:i + 200_000]],
                                 S[ok[i:i + 200_000]]) for i in range(0, len(ok), 200_000)])
        r[k] = dict(acc=float((out.argmax(1) == y[ok]).float().mean()), nll=float(F.cross_entropy(out, y[ok])))
    return r


def dark_knowledge(P, y):
    """How much the teacher's soft label says beyond its top class: mean mass off the top class and the mean
    entropy (bits) of how it splits that mass over the remaining classes (0 by construction with 2 classes)."""
    top = P.argmax(1)
    off = 1 - P.max(1)
    rest = np.where(np.eye(P.shape[1], dtype=bool)[top], 0, P)
    rest = rest / np.maximum(rest.sum(1, keepdims=True), 1e-12)
    H = -(np.where(rest > 0, rest * np.log2(np.maximum(rest, 1e-12)), 0)).sum(1)
    return dict(off_top_mass=float(off.mean()), rest_entropy_bits=float(H.mean()),
                rest_entropy_max_bits=float(np.log2(P.shape[1] - 1)) if P.shape[1] > 2 else 0.0,
                teacher_train_acc=float((top == y).mean()))


def run3():
    from compress.common import load
    y3 = {k: np.load(DA / f"y3_{k}.npy") for k in ("train", "val", "test", "oos")}
    P3 = np.load(DA / "lgbm3_train_oof.npy")
    ok = y3["train"] >= 0
    mv = ok & (y3["train"] != 1)
    Pb = np.stack([P3[:, 0], P3[:, 2]], 1)
    Pb = Pb / Pb.sum(1, keepdims=True)
    yb = {k: np.where(v < 0, -1, np.where(v == 1, -1, (v == 2).astype(np.int64))) for k, v in y3.items()}
    save("three_class/teacher", dict(json.loads((DA / "teacher3_scores.json").read_text()),
                                     dark_3class=dark_knowledge(P3[ok], y3["train"][ok]),
                                     dark_binary=dark_knowledge(Pb[mv], yb["train"][mv]),
                                     class_share_train=[float((y3["train"][ok] == c).mean()) for c in range(3)]))
    tasks = {"3class": (np.nonzero(ok)[0], y3, P3, 3), "binary": (np.nonzero(mv)[0], yb, Pb, 2)}
    arms = [("direct", None, 1.0, "kd"), ("kd_tau1", True, 1.0, "kd"), ("kd_tau2", True, 2.0, "kd"),
            ("kd_tau4", True, 4.0, "kd"), ("logit", True, 1.0, "logit")]
    for arch in ARCHS:
        D, nf, ns = load(arch)
        for task, (idx, labels, P, C) in tasks.items():
            for name, use_t, tau, loss in arms:
                rows = []
                for s in SEEDS:
                    m, vl = fit_c(arch, D, idx, labels["train"][idx], P[idx] if use_t else None, labels["val"], C, s,
                                  tau=tau, loss=loss, epochs=EP(20))
                    rows.append(dict(seed=s, val_loss=vl, **eval_c(m, arch, D, labels)))
                r = summarise(rows)
                save(f"three_class/{arch}/{task}/{name}", r)
                log(f"run3 {arch} {task:6s} {name:8s}: test {r['test_acc']:.4f} [{r['test_min']:.4f}, {r['test_max']:.4f}] "
                    f"oos {r.get('oos_acc', float('nan')):.4f} val loss {r['val_loss']:.4f}")


# ------------------------------------------------------------------------------------------------ report
def report():
    r = json.loads((OUT / "metrics.json").read_text())
    L = ["# Distillation x compression, binary vs 3-class, weight importance", ""]
    for arch in ARCHS:
        if f"prune_kd/{arch}/dense" in r:
            L += [f"## Prune -> distil, {arch} (dense test {r[f'prune_kd/{arch}/dense']['test']['acc']:.4f})", "",
                  "| hidden units kept | weights kept | no fine-tune | hard labels | original KD target | self-distil (Minitron) |",
                  "|---|---|---|---|---|---|"]
            for keep in (0.5, 0.3, 0.15):
                k = f"prune_kd/{arch}/keep{keep}"
                if f"{k}/self" not in r:
                    continue
                cells = [f"{r[f'{k}/{t}']['test_acc']:.4f} / {r[f'{k}/{t}'].get('oos_acc', float('nan')):.4f}" for t in ("hard", "teacher", "self")]
                L.append(f"| {keep:.0%} {r[f'{k}/self']['widths']} | {r[f'{k}/self']['weights_kept']:.0%} | "
                         f"{r[f'{k}/no_finetune']['test']['acc']:.4f} | " + " | ".join(cells) + " |")
            L.append("")
        if f"qat_kd/{arch}/float" in r:
            L += [f"## QAT + distillation, {arch} (float test {r[f'qat_kd/{arch}/float']['test']['acc']:.4f})", "",
                  "| bits | PTQ | QAT hard | QAT original KD | QAT self-distil |", "|---|---|---|---|---|"]
            for b in (8, 4):
                k = f"qat_kd/{arch}/int{b}"
                if f"{k}/self" not in r:
                    continue
                L.append(f"| int{b} | {r[f'{k}/ptq']['test']['acc']:.4f} | " + " | ".join(
                    f"{r[f'{k}/{t}']['test_acc']:.4f} / {r[f'{k}/{t}'].get('oos_acc', float('nan')):.4f}" for t in ("hard", "teacher", "self")) + " |")
            L.append("")
    if "three_class/teacher" in r:
        t = r["three_class/teacher"]
        L += ["## Binary vs 3-class", "", f"Teacher: {json.dumps({k: t[k] for k in ('test', 'dark_3class', 'dark_binary')})}", "",
              "| student | task | direct | KD tau 1 | KD tau 2 | KD tau 4 | logit matching |", "|---|---|---|---|---|---|---|"]
        for arch in ARCHS:
            for task in ("binary", "3class"):
                k = f"three_class/{arch}/{task}"
                if f"{k}/logit" not in r:
                    continue
                L.append(f"| {arch} | {task} | " + " | ".join(
                    f"{r[f'{k}/{a}']['test_acc']:.4f}" for a in ("direct", "kd_tau1", "kd_tau2", "kd_tau4", "logit")) + " |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"weights": weights, "prune_kd": prune_kd, "qat_kd": qat_kd, "prep3": prep3, "run3": run3,
     "report": report}[sys.argv[1]]()
