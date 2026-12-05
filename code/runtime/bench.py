"""Export a student to the C runtime (float32 or int8), check its outputs against PyTorch, time it at batch 1.

    from runtime.bench import c_latency
    r = c_latency(model, "mlp", D["test"], quant=None)          # float32
    r = c_latency(qmodel, "raw_conv", D["test"], quant=True)    # int8 (model wrapped by compress.quant)

Returns p50 / p99 / mean ns per prediction, and agreement with the PyTorch probabilities on 5,000 rows.
"""
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

import os
SRC = Path(os.environ.get("STUDENT_BENCH_SRC") or Path(__file__).resolve().parent / "student_bench.c")
BIN = Path(tempfile.gettempdir()) / ("student_bench_bin" + ("_alt" if os.environ.get("STUDENT_BENCH_SRC") else ""))


def build():
    if not BIN.exists() or BIN.stat().st_mtime < SRC.stat().st_mtime:
        subprocess.run(["clang", "-O3", "-ffast-math", "-mcpu=apple-m1", "-o", str(BIN), str(SRC), "-lm"], check=True)


def _layers(model, arch):
    seq = [model.conv[0], model.conv[2]] if arch == "raw_conv" else []
    return seq + [model.net[0], model.net[2], model.net[4]]


def export(model, arch, path, quant=False):
    mods = _layers(model, arch)
    # duck-typed: quant.py runs as __main__, so its QWrap class is not compress.quant.QWrap
    base = [m.mod if hasattr(m, "mod") else m for m in mods]
    lin = base[-3:]
    emb = model.emb.weight.detach().float().numpy()
    if arch == "raw_conv":
        c1, c2 = base[0].out_channels, base[1].out_channels
        K, C = 10, base[0].in_channels
    else:
        c1 = c2 = K = C = 0
    n_feat = lin[0].in_features - emb.shape[1] - (c2 * (K - 4) if arch == "raw_conv" else 0)
    # quant: False float32; True / 1 int8 with per-tensor input scales; 2 int8 with per-input-channel scales
    # on the first layers (QWrap(pc=True)), folded into the weights
    hdr = [1 if arch == "raw_conv" else 0, int(quant), n_feat, emb.shape[1], emb.shape[0], K, C, c1, c2,
           lin[0].out_features, lin[1].out_features, lin[2].out_features]
    with open(path, "wb") as f:
        f.write(struct.pack("<12i", *hdr))
        f.write(emb.astype("<f4").tobytes())
        for m, b in zip(mods, base):
            w = b.weight.detach().float()
            bias = b.bias.detach().float().numpy().astype("<f4")
            if quant and getattr(m, "pc", False):
                s_vec = m.s_in.detach().float()
                w = w * (s_vec.view(1, -1, 1) if w.dim() == 3 else s_vec.view(1, -1))
                sw = (w.abs().flatten(1).amax(1) / 127).clamp(min=1e-12)
                qw = torch.clamp(torch.round(w / sw.view(-1, *[1] * (w.dim() - 1))), -127, 127).to(torch.int8)
                f.write(s_vec.numpy().astype("<f4").tobytes())
                f.write(qw.numpy().tobytes())
                f.write(sw.numpy().astype("<f4").tobytes())
            elif quant:
                s_in = float(m.s_in)
                sw = (w.abs().flatten(1).amax(1) / 127).clamp(min=1e-12)
                qw = torch.clamp(torch.round(w / sw.view(-1, *[1] * (w.dim() - 1))), -127, 127).to(torch.int8)
                f.write(struct.pack("<f", s_in))
                f.write(qw.numpy().tobytes())
                f.write(sw.numpy().astype("<f4").tobytes())
            else:
                f.write(w.numpy().astype("<f4").tobytes())
            f.write(bias.tobytes())
    return hdr


def c_latency(model, arch, split, quant=False, n_rows=5000, n_timed=20000):
    """Run the C runtime on n_rows rows of `split` = (X, R, S, Y); returns timing and agreement with PyTorch."""
    from compress.common import probs
    build()
    X, R, S, Y = split
    idx = torch.arange(min(n_rows, len(X)))
    parts = [X[idx]] + ([R[idx].flatten(1)] if arch == "raw_conv" else []) + [S[idx].float().unsqueeze(1)]
    rows = torch.cat(parts, 1).numpy().astype("<f4")
    p_torch = probs(model, arch, (X[idx], None if R is None else R[idx], S[idx], Y[idx]))
    with tempfile.TemporaryDirectory() as d:
        blob, inp, out = Path(d) / "m.bin", Path(d) / "x.bin", Path(d) / "y.bin"
        export(model, arch, blob, quant)
        rows.tofile(inp)
        r = subprocess.run([str(BIN), str(blob), str(inp), str(len(idx)), str(out), str(n_timed)],
                           capture_output=True, text=True, check=True)
        p_c = np.fromfile(out, dtype="<f4")
    res = json.loads(r.stdout)
    res.update(max_abs_prob_diff=float(np.abs(p_c - p_torch).max()),
               decision_agreement=float(((p_c > 0.5) == (p_torch > 0.5)).mean()))
    return res
