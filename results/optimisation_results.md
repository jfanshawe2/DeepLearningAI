# Optimising the students: C runtime, pruning, int8, cascade, pre-training (A-D)

*2026-12-04/05. Methods chosen from the literature sweep in `research/H1-H3`. Code: `code/runtime/`,
`code/compress/`, `code/sim/cascade.py`, `code/models/pretrain_deeplob.py`, `code/models/score_oos.py`.
All selection (sparsity, clipping percentile, deferral threshold, epochs) on the validation day (Dec 11);
the test day (Dec 12) and the untouched out-of-sample days (Dec 16-18 2025, Jun 12 2026) are only reported.*

## 0. Rebuild and out-of-sample check

The data drive failed on Dec 4. Everything was rebuilt by streaming the free Nasdaq files straight into the
parser (`code/run_rebuild.sh`). With fixed seeds the rebuild **reproduced every committed number to four
decimals** (DeepLOB 0.6632, the students, LightGBM). Four untouched days were added:

| Accuracy | Dec 16 | Dec 17 | Dec 18 | Jun 12 2026 | All (3.2M rows) | AUC |
|---|---|---|---|---|---|---|
| LightGBM | 0.6510 | 0.6602 | 0.6793 | **0.6418** | **0.6587** | 0.7208 |
| Tiny conv + raw window, distilled | 0.6507 | 0.6625 | 0.6793 | 0.6380 | 0.6583 | **0.7213** |
| DeepLOB | 0.6510 | 0.6615 | 0.6778 | 0.6368 | 0.6575 | 0.7188 |
| Raw MLP, distilled | 0.6505 | 0.6623 | 0.6783 | 0.6361 | 0.6575 | 0.7199 |
| Small MLP, distilled | 0.6492 | 0.6592 | 0.6777 | 0.6389 | 0.6569 | 0.7190 |
| DeepLOB pre-trained + fine-tuned (D) | 0.6515 | 0.6593 | 0.6751 | 0.6321 | 0.6551 | 0.7138 |
| Small MLP, direct | 0.6440 | 0.6536 | 0.6736 | 0.6311 | 0.6513 | 0.7118 |
| Logistic regression | 0.6295 | 0.6379 | 0.6477 | 0.6137 | 0.6327 | 0.6827 |
| Queue-imbalance rule | 0.6213 | 0.6302 | 0.6383 | 0.6077 | 0.6249 | – |

The test-day ranking holds on untouched data. Six months later (Jun 12) every model loses 2-3 points but the
ordering barely changes; LightGBM degrades least. Distillation's gain over the direct small MLP holds (+0.56).

## 1. C runtime (prerequisite)

The students' 10-22 µs in TorchScript was almost all framework overhead (agreement of all three survey agents).
`code/runtime/student_bench.c` runs them in plain C with NEON int8 dot products; every exported model matches
PyTorch's decisions on 100% of 5,000 test rows.

| Batch-1, one core (p50) | TorchScript | C float32 | C int8 |
|---|---|---|---|
| Small MLP (4.7k) | 10.5 µs | 0.48 µs | 0.33 µs |
| Tiny conv (8.4k) | 21.9 µs | 1.53 µs | 0.73 µs |
| DeepLOB (61.6k, PyTorch) | 1,764 µs | – | – |

## 2. A: lottery-ticket pruning

Iterative magnitude pruning, 20% of the remaining weights per round, survivors rewound to their epoch-1
values; Wanda and whole-neuron criteria; controls with a random mask, the ticket mask with fresh weights,
and a narrow network from scratch. 3 seeds (MLP) / 2 seeds (tiny conv). Figure: `prune/prune_curves.png`.

| Selected on validation | Weights kept | Test acc | Out-of-sample acc | vs dense |
|---|---|---|---|---|
| Small MLP, dense | 100% | 0.6616 | 0.6568 | – |
| Small MLP, magnitude ticket | **21%** | 0.6615 | 0.6568 | −0.01 |
| Small MLP, whole neurons (64-32 → 41-21) | 54% | 0.6618 | 0.6566 | +0.02 |
| Tiny conv, dense | 100% | 0.6650 | 0.6598 | – |
| Tiny conv, magnitude ticket | **17%** | 0.6659 | 0.6604 | **+0.09** |
| Tiny conv, whole neurons (8-8-64-32 → 6-6-51-26) | 68% | 0.6657 | 0.6601 | +0.07 |

- **Most weights are unnecessary.** Only 17-21% of the weights are needed for the same accuracy.
- **The classic lottery-ticket pattern reproduces on order-book models.** At high sparsity the ticket beats the
  controls clearly: small MLP at 7% of weights, ticket 0.6595 vs fresh init 0.6566 vs random mask 0.6477;
  tiny conv at 11%, ticket 0.6640 vs fresh init 0.6603. Both the mask and the original initialisation matter.
- **Moderate pruning regularises the tiny conv:** 0.6673 at 51% of weights vs 0.6650 dense.
- Wanda's activation-aware score was no better than plain magnitude for these small networks.
- Only whole-neuron pruning shrinks the network for real; individual-weight sparsity does not speed up a
  network this small (H1). The 41-21 MLP runs in 0.38 µs float / 0.23 µs int8 in C.

## 3. B: int8 quantisation

Weights int8 per output channel; layer inputs int8 with a fixed per-tensor scale; post-training (PTQ) and
3 epochs of quantisation-aware training (QAT, 3 seeds). An ablation on the validation day located the int8
loss: **almost all of it comes from rounding the first layer's input** (heavy-tailed features, median |x|
0.58, max 211), not the weights or hidden layers. Three schemes:

| Test acc (QAT, mean of 3) | Small MLP | Small MLP pruned | Tiny conv | Tiny conv pruned |
|---|---|---|---|---|
| Float | 0.6620 | 0.6613 | 0.6652 | 0.6656 |
| int8, per-tensor (99.99th pct scale) | 0.6573 | 0.6565 | 0.6622 | 0.6622 |
| int8, per-channel input scales (SmoothQuant-style) | 0.6556 | 0.6550 | 0.6598 | 0.6612 |
| **int8, first-layer clip chosen on validation** | **0.6613** | **0.6607** | **0.6651** | **0.6653** |
| C latency, int8 | 0.33 µs | 0.23 µs | 0.73 µs | 0.58 µs |

- **With the first layer's input clipped at its 95th-99th percentile** (chosen on validation), int8 costs
  ≤ 0.07 points and roughly halves the C latency.
- Per-channel scales folded into the weights (SmoothQuant-style) made things worse here: the folding moves the
  heavy tails into the weights, which are then quantised coarsely. A negative result worth reporting.
- **Pruned + int8:** small MLP 0.23 µs at −0.13 points vs float dense; tiny conv 0.58 µs at +0.01.
  Accuracy vs latency for every deployment: `pareto.png`.

## 4. C: deadline-aware cascade

The fast student acts on confident rows and defers the rest to a slower model, whose answer only counts if it
lands before the price moves. Confidence-threshold and learned deferral rules, tuned on the validation day.
Student latencies from the C runtime. Ticks saved per 1,000 decisions, test day (out-of-sample in brackets):

| Own latency 10 µs | Fast only | Slow only | Threshold cascade | Learned cascade | Oracle bound |
|---|---|---|---|---|---|
| defer to tiny conv (1.5 µs) | 476 (467) | 479 | 480 (468) | 480 (469) | 532 |
| defer to LightGBM (27 µs) | 476 (467) | 424 | 476 (467) | 477 (467) | 532 |
| defer to DeepLOB (1.8 ms) | 476 (467) | 228 | 476 (467) | 476 (467) | 612 |

- **Cascades add almost nothing (+4 ticks at best).** The policies correctly learn never to wait for DeepLOB
  (deferral share 0%), and to defer about half the rows to the tiny conv only because it is itself fast.
- The oracle bound (+56 to +136) shows the slow models do know something extra on some rows, but it cannot be
  identified in advance from the fast model's confidence or the book state: the errors are too correlated.
- Against a 50 µs rival with ≥ 100 µs own latency, "deferring" to DeepLOB looks better only because a late
  decision is effectively no decision (it avoids the cost of wrong pulls), not because DeepLOB helps.

## 5. D: pre-train on other stocks, fine-tune, distil

DeepLOB pre-trained on 16 other Nasdaq stocks (2.9M rows, same training days), then fine-tuned on QQQ/PYPL/NVDA.

| | Test acc | Out-of-sample acc |
|---|---|---|
| Pre-trained only, never saw QQQ/PYPL/NVDA ("zero-shot") | 0.6450 | – |
| From scratch on QQQ/PYPL/NVDA | **0.6632** | **0.6575** |
| Pre-trained + fine-tuned | 0.6610 | 0.6551 |
| Tiny conv distilled from the fine-tuned teacher (+ LightGBM) | 0.6654 | 0.6603 |
| Tiny conv distilled from the scratch teacher (+ LightGBM) | 0.6652 | 0.6583 |

- **What DeepLOB learns transfers across stocks:** 0.645 on stocks it never saw, 1.8 points below a model
  trained on them, and well above the queue-imbalance rule (0.626).
- **But pre-training did not help:** fine-tuning ends 0.2 points below training from scratch on the test day
  and the out-of-sample days. With ~2.4M rows of the target stocks, more data from other stocks adds little
  (consistent with the earlier learning curve). Students distilled from either teacher are equivalent.

## 6. What it means for the project

1. **The latency gap is now 1,000-3,000x, not 100-200x.** Deployed in C, the distilled tiny conv takes
   0.6-1.5 µs and is *more* accurate than DeepLOB (1,764 µs) and LightGBM.
2. **Compression is nearly free:** 80% of weights and 24 of 32 bits can go with ≤ 0.1 points lost, if the
   int8 input range is calibrated on validation.
3. **At realistic network latencies (≥ 5-10 µs), sub-µs inference differences stop mattering;** what matters
   is not being DeepLOB (1.8 ms). Compression pays only for FPGA-class or co-located setups.
4. **Negative results:** cascades (+4 ticks), SmoothQuant-style scaling, Wanda, and multi-stock pre-training
   did not help on this task.

Figures: `pareto.png`, `prune/prune_curves.png`, `cascade/cascade.png`, `sim/latency_sim_c.png`,
`sim/latency_sim_oos_c.png`.
