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
