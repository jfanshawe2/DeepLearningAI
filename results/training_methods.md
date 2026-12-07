# Distillation and fine-tuning: every method tried

*One place for all the training methods in the project. Details per experiment: `distill_results.md`
(distillation, raw-window students), `optimisation_results.md` §2, §3 and §5 (compression-aware training,
pre-training + fine-tuning). Code: `code/models/distill.py`, `distill_raw.py`, `students.py`,
`pretrain_deeplob.py`, `code/compress/`. Literature: `research/C_*.md`, `research/H3_*.md`.*

![DeepLOB baseline and distilled students](distillation.png)

*DeepLOB on its own, then each student trained alone and distilled (`code/analysis/plot_distillation.py`). The full
teacher x student grid, including the raw MLP and LightGBM-only teachers, is in `training_methods.png`.*

## Setup common to all

- **Task:** direction of the next mid-price change at every best bid/ask update; QQQ, PYPL, NVDA pooled.
- **Split:** train Dec 8-10 2025, validate Dec 11 (all selection: epochs, variants, hyper-parameters), test Dec 12;
  untouched out-of-sample days Dec 16-18 2025 and Jun 12 2026, scored once at the end.
- **Teachers:** DeepLOB (raw 100-update x 40-value book window, 61.6k params, 1.76 ms per prediction on CPU) and
  LightGBM (34 hand-made features, 27 µs). LightGBM's soft labels are **cross-fitted** (each training day labelled
  by a model trained on the other two), so they are not over-confident fits to their own rows. DeepLOB's training-row
  outputs are in-sample (it barely overfits: train loss 0.59 vs validation 0.60).
- **Students:** small MLP (34 features, 4.7k params), raw MLP (features + last 10 book updates x top 5 levels,
  17k), tiny conv (same inputs, Conv1d over the 10 updates, 8.4k).
- **Distillation loss** (Hinton et al. 2015): soft cross-entropy against α · true label + (1 − α) · teacher P(up).
  Early stopping always on validation loss against the **true** labels, so every variant is selected the same way.
  3 seeds per variant.

## All methods (test accuracy, mean of 3 seeds [min, max])

| Family | Student / model | Method | Test | Out-of-sample* |
|---|---|---|---|---|
| Baseline | Small MLP | true labels only | 0.6569 [0.6566, 0.6575] | 0.6513 |
| **Soft-label distillation** | Small MLP | DeepLOB teacher, α = 0.5 | 0.6584 [0.6573, 0.6593] | |
| | | DeepLOB teacher, α = 0 (teacher only) | 0.6540 [0.6537, 0.6543] | |
| | | **LightGBM teacher, α = 0.5** | **0.6618** [0.6615, 0.6620] | **0.6569** |
| | | LightGBM teacher, α = 0 | 0.6615 [0.6613, 0.6617] | |
| | | DeepLOB + LightGBM average, α = 0.5 | 0.6607 [0.6602, 0.6610] | |
| | | average, α = 0 | 0.6602 [0.6602, 0.6604] | |
| **Distillation + raw-book inputs** | Raw MLP | no teacher | 0.6606 [0.6594, 0.6613] | |
| | | DeepLOB / LightGBM teacher | 0.6616 / 0.6624 | |
| | | **average teacher** | **0.6631** [0.6624, 0.6635] | 0.6575 |
| | Tiny conv | no teacher | 0.6611 [0.6603, 0.6620] | |
| | | DeepLOB / LightGBM teacher | 0.6635 / 0.6637 | |
| | | **average teacher** | **0.6652** [0.6646, 0.6659] | 0.6583 |
| **Pre-train then fine-tune** | DeepLOB | from scratch on QQQ/PYPL/NVDA | 0.6632 | 0.6575 |
| | | pre-trained on 16 other stocks, no fine-tuning ("zero-shot") | 0.6450 | |
| | | pre-trained, then LSTM + output layer for 1 epoch, then all layers at lr 0.001 | 0.6610 | 0.6551 |
| **Distil from the fine-tuned teacher** | Tiny conv | fine-tuned DeepLOB, α = 0.5 | 0.6655 [0.6634, 0.6676] | 0.6599 |
| | | fine-tuned DeepLOB + LightGBM average | 0.6654 [0.6652, 0.6657] | 0.6603 |
| | Small MLP | fine-tuned DeepLOB + LightGBM average | 0.6611 [0.6606, 0.6616] | 0.6564 |
| **Compression-aware fine-tuning** | Small MLP / tiny conv | lottery-ticket retraining (rewind to epoch 1, 20% pruned per round) | 0.6615 at 21% of weights / 0.6659 at 17% | 0.6568 / 0.6604 |
| | Small MLP / tiny conv | int8 quantisation-aware training, 3 epochs, first-layer clip | 0.6613 / 0.6651 | 0.6559 / 0.6594 |
| *References* | LightGBM / DeepLOB | the teachers themselves | *0.6629 / 0.6632* | *0.6587 / 0.6575* |

\* Out-of-sample = Dec 16-18 2025 + Jun 12 2026 (3.2M rows), seed-0 model or mean of seeds where available.

## What the study shows

1. **Distillation helps every student**, by +0.25 to +0.5 points over training on labels alone, at no inference cost.
2. **The best teacher depends on what the student can see.** For the features-only MLP, LightGBM (built on those same
   features) is the best teacher and DeepLOB the worst; DeepLOB alone as the target even hurts (α = 0: 0.6540).
   Once the student also sees the raw book window, DeepLOB starts to help and the DeepLOB + LightGBM average becomes
   the best teacher. A student can only absorb the part of the teacher's knowledge its inputs can express.
3. **The best student beats both teachers:** tiny conv from the averaged teacher, 0.6652 vs 0.6632 (DeepLOB) and
   0.6629 (LightGBM), at 0.6-1.5 µs in C instead of 1,764 µs and 27 µs. On the untouched days it is level with
   them (0.6583 vs 0.6575 / 0.6587).
4. **Mixing in the true labels matters** (α = 0.5 ≥ α = 0 in every pair).
5. **Pre-training transfers but does not help here:** a DeepLOB that never saw the target stocks gets 0.645, but
   fine-tuning it ends 0.2 points below training from scratch, and its students are no better. With ~2.4M rows of
   the target stocks, extra stocks add little (consistent with the learning curve: 1 → 3 days adds 0.2-0.4 points).
6. **Compression-aware fine-tuning keeps the accuracy:** rewound retraining after pruning to 17-21% of weights, and
   3 epochs of quantisation-aware training, both stay within 0.1 points of the dense float students.

## Distillation methods compared (2026-12-06/07)

*Code: `code/models/distill_methods.py`; full table: `distill_methods/summary.md`; figure: `distill_methods/methods_gain.png`.
Recommended by `research/C` and `research/H3` (K1, K5, K6, D2, D5, D6). Same rows, splits and selection rules; 3 seeds;
reference = standard KD (τ = 1, α = 0.5) retrained in the same run. Students renamed for clarity: small MLP =
**Feature MLP**, tiny conv = **Mini-DeepLOB**.*

![Distillation methods](distill_methods/methods_gain.png)

| Method | Feature MLP: test / untouched | Mini-DeepLOB: test / untouched |
|---|---|---|
| Standard KD (reference) | 0.6616 / 0.6567 | 0.6644 / 0.6591 |
| Temperature (τ = 4, chosen on validation) | 0.6617 / 0.6569 | 0.6647 / 0.6598 |
| Logit matching (MSE on teacher logits, D2) | 0.6620 / 0.6566 | 0.6646 / 0.6597 |
| Born-again, 2nd generation (K5) | 0.6611 / 0.6561 | 0.6650 / 0.6595 |
| FitNets: copy DeepLOB's LSTM state (K1, β = 0.1 chosen on validation; β = 1 hurts) | n/a | **0.6656 / 0.6606** |
| **Teacher-labelled extra data** (K6 / D5; +1.8M unused book updates labelled by the teachers) | 0.6623 / 0.6577 | **0.6670 / 0.6620** |
| Distil into small trees (15-leaf LightGBM, soft vs hard labels) | 0.6610 vs 0.6614 | |

**Latency-matched teacher (D6)**, scored on the move after the delay (y_L):

| | Usual student | Trained directly on y_L | Distilled from LightGBM on y_L | Distilled from DeepLOB on y_L |
|---|---|---|---|---|
| L = 0.1 ms, Mini-DeepLOB test / untouched | 0.6236 / 0.6135 | 0.6207 / 0.6108 | 0.6237 / 0.6142 | – |
| L = 1 ms, Mini-DeepLOB test / untouched | 0.5538 / 0.5514 | 0.5531 / 0.5536 | 0.5551 / 0.5555 | 0.5554 / 0.5553 |

**Reading.** With a binary target the teacher's soft label is a single probability, so methods that only reshape it
(temperature, logit matching, born-again, tree students) change nothing, as the research predicted. The methods
that help give the student *more information*: more inputs labelled by the teacher (+0.26 test / +0.29 untouched for
Mini-DeepLOB) or the teacher's internal features (+0.12 / +0.15), and both help only the student that reads the raw
book. The signal decays fast with delay (0.66 → 0.62 at 0.1 ms → 0.55 at 1 ms); matching the teacher to a 1 ms delay
adds ~0.4 points on untouched days, while training directly on the delayed label is worse (it is noisier).
