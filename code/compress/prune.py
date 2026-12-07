"""A. Iterative magnitude pruning with rewinding (lottery tickets) on the distilled students.

Protocol (research/H1_pruning_quantization_survey.md):
  1. Train the dense student (distillation target of its best variant); keep its weights after 1 epoch.
  2. Each round: score importance on the trained weights, remove 20% of the remaining weights per layer
     (10% for the output layer), REWIND the survivors to their epoch-1 values and retrain with the mask.
Arms (importance criterion):
  imp_unstructured  |w|
  imp_wanda         |w| x L2 norm of the layer input (Sun et al. 2023), on 50k training rows
  imp_structured    whole hidden units / conv channels: ||incoming|| x ||outgoing||, 20% of units per round
Controls at the same sparsity:
  random_mask       random positions, same per-layer sparsity, same rewind point
  random_reinit     the imp_unstructured mask with FRESH random weights (tests whether the ticket's init matters)
  narrow_scratch    a dense network as narrow as imp_structured's surviving units, trained from scratch
Selection: per arm, the sparsest round whose mean validation loss is within max(0.0005, 1 seed-sd) of the
dense model's. Test day and out-of-sample days are only reported.

    python code/compress/prune.py --arch mlp       # ~1-1.5 h on CPU
    python code/compress/prune.py --arch raw_conv  # ~2 h
    python code/compress/prune.py --report         # selection + figure from saved results

Outputs: results/prune/<arch>.json, results/prune/prune_curves.png; selected structured models (seed 0) in
$HFT_DATA_DIR/students/pruned_<arch>.pt (+ widths in the json) for the C runtime and quantisation.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from compress.common import (apply_masks, disk_ok, fwd, kd_target, load, log, make, prunable, scores,  # noqa: E402
                             train)

OUT = config.RESULTS_DIR / "prune"
STUDENTS = config.DATA_DIR / "students"
SETTINGS = {"mlp": dict(seeds=[0, 1, 2], rounds=12,
                        arms=["imp_unstructured", "imp_wanda", "imp_structured", "random_mask", "random_reinit",
                              "narrow_scratch"]),
            "raw_conv": dict(seeds=[0, 1], rounds=10,
                             arms=["imp_unstructured", "imp_structured", "random_reinit", "narrow_scratch"])}
RATE, OUT_RATE = 0.2, 0.1


def unit_layers(arch, model):
    """Hidden layers whose output units can be removed: (weight name of the layer, weight name of the next
    layer, how many input columns of the next layer each unit feeds)."""
    if arch == "mlp":
        return [("net.0.weight", "net.2.weight", 1), ("net.2.weight", "net.4.weight", 1)]
    t_out = 10 - 4                                                 # conv positions after two k=3 convs
    return [("conv.0.weight", "conv.2.weight", 1), ("conv.2.weight", "net.0.weight", t_out),
            ("net.0.weight", "net.2.weight", 1), ("net.2.weight", "net.4.weight", 1)]


def feat_offset(arch, model):
    """Column offset in net.0's input where the conv features start (after the 34 hand-made features)."""
    return model.net[0].in_features - model.emb.embedding_dim - model.conv[2].out_channels * 6


def input_norms(model, arch, D, n=50_000):
    """L2 norm of each input column of every prunable layer on n training rows (for Wanda)."""
    norms, hooks = {}, []
    names = dict(prunable(model))

    def hook(name):
        def f(mod, inp, out):
            x = inp[0].detach()
            if x.dim() == 3:  # Conv1d input (B, C, T): norm per input channel, repeated over the kernel
                norms[name] = x.pow(2).sum((0, 2)).sqrt()
            else:
                norms[name] = x.pow(2).sum(0).sqrt()
        return f
    for mname, mod in model.named_modules():
        if mname + ".weight" in names:
            hooks.append(mod.register_forward_hook(hook(mname + ".weight")))
    X, R, S, _ = D["train"]
    idx = torch.arange(min(n, len(X)), device=X.device)
    with torch.no_grad():
        fwd(model, arch, X[idx], None if R is None else R[idx], S[idx])
    for h in hooks:
        h.remove()
    return norms


def prune_unstructured(model, masks, arch, D, wanda=False):
    norms = input_norms(model, arch, D) if wanda else None
    params = prunable(model)
    new = {}
    for i, (n, p) in enumerate(params):
        rate = OUT_RATE if i == len(params) - 1 else RATE
        score = p.detach().abs()
        if wanda:
            w = norms[n]
            score = score * (w.view(1, -1, 1) if p.dim() == 3 else w.view(1, -1))
        score = score * masks[n]
        alive = int(masks[n].sum())
        k = int(round(alive * rate))
        m = masks[n].clone()
        if k > 0:
            thr = torch.kthvalue(score[masks[n] > 0].flatten().cpu(), k).values.item()
            m[(score <= thr) & (masks[n] > 0)] = 0
        new[n] = m
    return new


def prune_structured(model, masks, arch, units):
    """Remove RATE of the alive units in each hidden layer by ||incoming|| x ||outgoing||."""
    new = {k: v.clone() for k, v in masks.items()}
    sd = dict(model.named_parameters())
    for li, (wn, nxt, rep) in enumerate(unit_layers(arch, model)):
        alive = units[li]
        if len(alive) <= 2:
            continue
        W, Wn = sd[wn].detach(), sd[nxt].detach()
        off = feat_offset(arch, model) if (arch == "raw_conv" and nxt == "net.0.weight") else 0
        imp = {}
        for j in alive:
            inc = W[j].norm()
            if Wn.dim() == 3:
                out = Wn[:, j].norm()
            else:
                cols = list(range(off + j * rep, off + (j + 1) * rep))
                out = Wn[:, cols].norm()
            imp[j] = float(inc * out)
        k = max(1, int(round(len(alive) * RATE)))
        drop = sorted(alive, key=lambda j: imp[j])[:k]
        for j in drop:
            alive.remove(j)
            new[wn][j] = 0
            if Wn.dim() == 3:
                new[nxt][:, j] = 0
            else:
                new[nxt][:, off + j * rep: off + (j + 1) * rep] = 0
            bias = wn.replace("weight", "bias")
            new.setdefault(bias, torch.ones_like(sd[bias]))
            new[bias][j] = 0
    return new


def sparsity(model, masks):
    tot = sum(p.numel() for _, p in prunable(model))
    alive = sum(int(masks[n].sum()) for n, _ in prunable(model))
    return 1 - alive / tot, alive


def random_like(masks, model, seed):
    g = torch.Generator().manual_seed(seed)
    new = {}
    for n, _ in prunable(model):
        m = masks[n]
        k = int(m.sum())
        flat = torch.zeros(m.numel())
        flat[torch.randperm(m.numel(), generator=g)[:k]] = 1
        new[n] = flat.view_as(m).to(m.device)
    return new


def run(arch, threads, smoke=False):
    torch.set_num_threads(threads)
    S = dict(SETTINGS[arch])
    if smoke:  # tiny end-to-end check: 1 seed, 2 rounds, 1 epoch per training run
        import compress.common as C
        S.update(seeds=[0], rounds=2)
        C.train.__defaults__ = (None, 1) + C.train.__defaults__[2:]
    D, n_feat, n_sym = load(arch)
    tgt, var = kd_target(arch, D["train"][3])
    log(f"{arch}: target from variant {var}; rows {len(D['train'][3]):,}; oos {'oos' in D}")
    OUT.mkdir(parents=True, exist_ok=True)
    STUDENTS.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{arch}.json"
    res = json.loads(path.read_text()) if path.exists() else {"arch": arch, "variant": var, "runs": {}}
    for seed in S["seeds"]:
        if not disk_ok():
            log("low disk; stopping")
            break
        model = make(arch, n_feat, n_sym)
        torch.manual_seed(seed)
        for mod in model.modules():
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()
        dense_state, _, rewind = train(model, arch, D, tgt, seed=seed, save_at_epoch=1)
        full = {n: torch.ones_like(p) for n, p in prunable(model)}
        rec = {"dense": dict(round=0, sparsity=0.0, **scores(model, arch, D))}
        log(f"  seed {seed} dense: val {rec['dense']['val_loss']:.5f} test {rec['dense']['test']['acc']:.4f}")
        arm_masks = {}
        for arm in [a for a in S["arms"] if a.startswith("imp_")]:
            masks = copy.deepcopy(full)
            units = [list(range(model.state_dict()[wn].shape[0])) for wn, _, _ in unit_layers(arch, model)]
            model.load_state_dict(dense_state)
            rec[arm], arm_masks[arm] = [], []
            for r in range(1, S["rounds"] + 1):
                if arm == "imp_structured":
                    masks = prune_structured(model, masks, arch, units)
                else:
                    masks = prune_unstructured(model, masks, arch, D, wanda=(arm == "imp_wanda"))
                model.load_state_dict(rewind)
                train(model, arch, D, tgt, masks=masks, seed=seed)
                sp, alive = sparsity(model, masks)
                row = dict(round=r, sparsity=sp, alive=alive, **scores(model, arch, D))
                if arm == "imp_structured":
                    row["widths"] = [len(u) for u in units]
                rec[arm].append(row)
                arm_masks[arm].append(copy.deepcopy(masks))
                log(f"  seed {seed} {arm} r{r}: sparsity {sp:.3f} val {row['val_loss']:.5f} "
                    f"test {row['test']['acc']:.4f}")
        for arm in [a for a in S["arms"] if not a.startswith("imp_")]:
            rec[arm] = []
            for r in range(1, S["rounds"] + 1):
                ref = arm_masks["imp_unstructured"][r - 1]
                if arm == "random_mask":
                    m = random_like(ref, model, 1000 * seed + r)
                    model.load_state_dict(rewind)
                    train(model, arch, D, tgt, masks=m, seed=seed)
                    sp, _ = sparsity(model, m)
                elif arm == "random_reinit":
                    torch.manual_seed(10_000 + 100 * seed + r)
                    model = make(arch, n_feat, n_sym)
                    train(model, arch, D, tgt, masks=ref, seed=seed)
                    sp, _ = sparsity(model, ref)
                else:  # narrow_scratch
                    widths = rec["imp_structured"][r - 1]["widths"]
                    w = tuple(widths) if arch == "mlp" else (widths[1], widths[2], widths[3])
                    torch.manual_seed(20_000 + 100 * seed + r)
                    model = make(arch, n_feat, n_sym, widths=w)
                    train(model, arch, D, tgt, seed=seed)
                    sp = rec["imp_structured"][r - 1]["sparsity"]
                rec[arm].append(dict(round=r, sparsity=sp, **scores(model, arch, D)))
                log(f"  seed {seed} {arm} r{r}: sparsity {sp:.3f} test {rec[arm][-1]['test']['acc']:.4f}")
            model = make(arch, n_feat, n_sym)
        res["runs"][str(seed)] = rec
        path.write_text(json.dumps(res, indent=1))
        if seed == S["seeds"][0]:  # keep seed 0's structured masks for export after selection
            torch.save({"rewind": rewind, "masks": arm_masks.get("imp_structured"), "seed": seed},
                       STUDENTS / f"prune_{arch}_structured_masks.pt")


def select(arch):
    res = json.loads((OUT / f"{arch}.json").read_text())
    runs = res["runs"]
    dense = np.array([r["dense"]["val_loss"] for r in runs.values()])
    tol = max(0.0005, float(dense.std()))
    out = {"dense": dict(val_loss=float(dense.mean()), tolerance=tol,
                         test_acc=float(np.mean([r["dense"]["test"]["acc"] for r in runs.values()])),
                         oos_acc=float(np.mean([r["dense"].get("oos", {}).get("acc", np.nan) for r in runs.values()])))}
    arms = [a for a in next(iter(runs.values())) if a != "dense"]
    for arm in arms:
        n_rounds = min(len(r[arm]) for r in runs.values())
        vl = np.array([[r[arm][k]["val_loss"] for k in range(n_rounds)] for r in runs.values()])
        ok = [k for k in range(n_rounds) if vl[:, k].mean() <= dense.mean() + tol]
        k = max(ok) if ok else None
        curve = [dict(round=j + 1, sparsity=float(np.mean([r[arm][j]["sparsity"] for r in runs.values()])),
                      val_loss=float(vl[:, j].mean()),
                      test_acc=[r[arm][j]["test"]["acc"] for r in runs.values()],
                      oos_acc=[r[arm][j].get("oos", {}).get("acc") for r in runs.values()])
                 for j in range(n_rounds)]
        out[arm] = dict(selected_round=None if k is None else k + 1, curve=curve)
        if k is not None:
            out[arm].update(selected_sparsity=curve[k]["sparsity"], test_acc=float(np.mean(curve[k]["test_acc"])),
                            oos_acc=float(np.nanmean([x for x in curve[k]["oos_acc"] if x is not None] or [np.nan])))
            if arm == "imp_structured":
                out[arm]["widths"] = next(iter(runs.values()))[arm][k]["widths"]
    return out


def export_structured(arch, sel):
    """Physically shrink seed 0's selected structured model (drop pruned units) and save it."""
    k = sel["imp_structured"].get("selected_round")
    if not k:
        return None
    D, n_feat, n_sym = load(arch, with_oos=False)
    tgt, _ = kd_target(arch, D["train"][3])
    saved = torch.load(STUDENTS / f"prune_{arch}_structured_masks.pt", map_location=D["train"][0].device)
    masks = saved["masks"][k - 1]
    model = make(arch, n_feat, n_sym)
    model.load_state_dict(saved["rewind"])
    train(model, arch, D, tgt, masks=masks, seed=saved["seed"])   # retrain the selected ticket (seed 0)
    sd = model.state_dict()
    keep = [torch.nonzero(masks[wn].flatten(1).abs().sum(1) > 0).flatten() for wn, _, _ in unit_layers(arch, model)]
    widths = [len(k_) for k_ in keep]
    small = make(arch, n_feat, n_sym, widths=tuple(widths) if arch == "mlp" else (widths[1], widths[2], widths[3]))
    ss = small.state_dict()
    if arch == "mlp":
        a, b = keep
        ss["emb.weight"] = sd["emb.weight"]
        ss["net.0.weight"], ss["net.0.bias"] = sd["net.0.weight"][a], sd["net.0.bias"][a]
        ss["net.2.weight"], ss["net.2.bias"] = sd["net.2.weight"][b][:, a], sd["net.2.bias"][b]
        ss["net.4.weight"], ss["net.4.bias"] = sd["net.4.weight"][:, b], sd["net.4.bias"]
    else:
        c1, c2, h1, h2 = keep
        off = feat_offset(arch, model)
        ss["emb.weight"] = sd["emb.weight"]
        ss["conv.0.weight"], ss["conv.0.bias"] = sd["conv.0.weight"][c1], sd["conv.0.bias"][c1]
        ss["conv.2.weight"], ss["conv.2.bias"] = sd["conv.2.weight"][c2][:, c1], sd["conv.2.bias"][c2]
        conv_cols = torch.cat([torch.arange(off + j * 6, off + (j + 1) * 6) for j in c2.tolist()])
        cols = torch.cat([torch.arange(off), conv_cols, torch.arange(off + model.conv[2].out_channels * 6,
                                                                   model.net[0].in_features)]).to(sd["net.0.weight"].device)
        ss["net.0.weight"], ss["net.0.bias"] = sd["net.0.weight"][h1][:, cols], sd["net.0.bias"][h1]
        ss["net.2.weight"], ss["net.2.bias"] = sd["net.2.weight"][h2][:, h1], sd["net.2.bias"][h2]
        ss["net.4.weight"], ss["net.4.bias"] = sd["net.4.weight"][:, h2], sd["net.4.bias"]
    small.load_state_dict(ss)
    # check: the shrunk network gives the same outputs as the masked one
    from compress.common import probs
    diff = float(np.abs(probs(small, arch, D["val"]) - probs(model, arch, D["val"])).max())
    torch.save({"state": {k_: v.cpu() for k_, v in small.state_dict().items()}, "widths": widths},
               STUDENTS / f"pruned_{arch}.pt")
    log(f"  exported pruned_{arch}: widths {widths}, max |p diff| vs masked {diff:.2e}")
    return dict(widths=widths, max_prob_diff=diff, params=sum(p.numel() for p in small.parameters()))


def report():
    """Selection on the validation day, export of the chosen structured model, then the figure."""
    arches = [a for a in ("mlp", "raw_conv") if (OUT / f"{a}.json").exists()]
    summary = {}
    for arch in arches:
        sel = select(arch)
        sel["export"] = export_structured(arch, sel)
        summary[arch] = sel
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    log("wrote", OUT / "summary.json")
    plot()


def plot():
    """Figure from results/prune/summary.json (no retraining)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    colors = {"imp_unstructured": "#2a78d6", "imp_wanda": "#eb6834", "imp_structured": "#1baf7a",
              "random_mask": "#8a8984", "random_reinit": "#eda100", "narrow_scratch": "#e87ba4"}
    names = {"imp_unstructured": "lottery ticket: weight magnitude", "imp_wanda": "lottery ticket: Wanda score",
             "imp_structured": "lottery ticket: whole neurons", "random_mask": "control: random mask",
             "random_reinit": "control: ticket mask, fresh init", "narrow_scratch": "control: narrow net from scratch"}
    import os
    poster = bool(os.environ.get("POSTER"))    # compact single-panel variant -> poster/figures/prune_curves.png
    summary = json.loads((OUT / "summary.json").read_text())
    if poster:
        summary = {"raw_conv": summary["raw_conv"]}
    titles = {"mlp": "Feature MLP (4.7k params, features only)", "raw_conv": "Mini-DeepLOB (8.4k params, features + raw window)"}
    fig, axes = plt.subplots(1, len(summary), figsize=(6.4, 4.3) if poster else (6.6 * len(summary), 4.6), dpi=200,
                             squeeze=False)
    for ax, (arch, sel) in zip(axes[0], summary.items()):
        for arm in names:
            if arm not in sel:
                continue
            v = sel[arm]
            x = [1 - c["sparsity"] for c in v["curve"]]
            y = [np.mean(c["test_acc"]) for c in v["curve"]]
            ax.plot(x, y, color=colors[arm], lw=2, label=names[arm], ls=":" if arm.startswith(("random", "narrow")) else "-")
            ax.fill_between(x, [min(c["test_acc"]) for c in v["curve"]], [max(c["test_acc"]) for c in v["curve"]],
                            color=colors[arm], alpha=0.12, lw=0)
            if v.get("selected_round"):
                c = v["curve"][v["selected_round"] - 1]
                ax.scatter([1 - c["sparsity"]], [np.mean(c["test_acc"])], color=colors[arm], s=45, zorder=5,
                           edgecolor="white", linewidth=1.2)
        ax.axhline(sel["dense"]["test_acc"], color="#52514e", lw=1, ls="--", label="dense (unpruned)")
        ax.set_xscale("log")
        ax.set_xlim(1.0, 0.035)
        ticks = [1.0, 0.5, 0.3, 0.2, 0.1, 0.05]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel("Weights remaining (log scale)", color="#52514e")
        ax.set_ylabel("Test accuracy, Dec 12", color="#52514e")
        ax.set_title(titles.get(arch, arch), loc="left", fontsize=10.5)
        ax.yaxis.grid(True, color="#e4e3df", lw=0.8)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2 if poster else 4, frameon=False, fontsize=7.5 if poster else 8,
               bbox_to_anchor=(0.5, 0.0 if poster else 0.035))
    if not poster:
        fig.text(0.01, 0.005, "Mean of seeds (band = min-max). Dots: sparsest round within the dense validation loss + "
                 "tolerance, chosen on the validation day (Dec 11). 20% of weights removed per round, rewound to epoch 1.",
                 fontsize=7, color="#8a8984")
    fig.tight_layout(rect=(0, 0.2 if poster else 0.14, 1, 1))
    out = (config.REPO / "poster" / "figures" / "prune_curves.png") if poster else OUT / "prune_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    log("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["mlp", "raw_conv"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--plot", action="store_true", help="redraw the figure from summary.json only")
    a = ap.parse_args()
    plot() if a.plot else report() if a.report else run(a.arch, a.threads, a.smoke)


if __name__ == "__main__":
    main()
