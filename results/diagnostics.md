# Deep-learning diagnostics: calibration, a toy model of distillation, scaling, error analysis

*2026-12-08. Code: `code/analysis/dl_diagnostics.py` (no project model retrained). Numbers: `diagnostics/metrics.json`.
Figures: `diagnostics/{calibration, toy, scaling, errors}.png`. Links to the course: HW1 (metrics, error costs),
HW2 (bias-variance, irreducible error), HW4 (scaling laws).*

## 1. Calibration: are the probabilities honest?

When a model says "70% up", does the price go up 70% of the time? ECE is the expected calibration error: the average
gap between predicted and observed frequency, over 15 equal-count bins.

| ECE (points) | Test day | Untouched days |
|---|---|---|
| Feature MLP | 0.21 | 0.27 |
| Mini-DeepLOB | 0.45 | 0.67 |
| LightGBM | 0.34 | 0.27 |
| DeepLOB | **1.57** | **2.08** |

On the training rows (the soft labels the students were distilled from):

| Teacher, training rows | ECE (points) |
|---|---|
| LightGBM, cross-fitted | 0.63 |
| DeepLOB, in-sample | 1.61 |
| DeepLOB + LightGBM average | 1.39 |

- **The distilled students are better calibrated than DeepLOB.** DeepLOB is over-confident at the extremes: when it
  says 0.9, the observed share of up-moves is 0.85. It also leans towards "up", with a recall of 69% for up-moves
  against 63% for down-moves.
- **This is consistent with the label-denoising explanation** (`distill_advanced.md`, section 4). The useful
  teachers give near-honest probabilities, and the best-calibrated teacher, cross-fitted LightGBM, was the best
  teacher for the Feature MLP.
- The students end up better calibrated than their teachers. Training on a mix of labels and soft labels pulls the
  probabilities back towards the observed frequencies.

## 2. Toy model: why soft labels help (bias-variance view, as in HW2)

**Setup.**
- A known P(up | x) on 10 inputs, so no model can exceed 67.0% accuracy (the irreducible error, as in HW2 1b).
- A one-hidden-layer MLP is trained on four targets: the 0/1 outcomes, the true probabilities (a perfect teacher),
  an over-confident teacher (logit × 2.5), and the 50/50 mix we use.
- 7 training sizes, 30 repetitions each.

Expected test accuracy (%):

| Training examples | 200 | 1,000 | 5,000 | 20,000 |
|---|---|---|---|---|
| 0/1 labels | 57.2 | 58.4 | 63.5 | 65.9 |
| 0.5 labels + 0.5 teacher | 59.7 | 62.8 | 65.9 | 66.5 |
| Perfect teacher | 65.4 | 66.5 | 66.6 | 66.7 |
| Over-confident teacher | 65.4 | 66.5 | 66.7 | 66.7 |

**What it shows.**
- A 0/1 outcome is the true probability plus coin-flip noise. Training on it means fitting that noise too, which is
  variance: a perfect teacher at 200 examples beats 0/1 labels at 20,000.
- The gain shrinks as data grows, because the noise averages out.
- On real data the teacher is not perfect and we have millions of rows, so the gain is small (+0.5 points) but real.
- The over-confident teacher does just as well here, because accuracy depends only on which side of 0.5 the target
  falls. Mis-calibration would show up in log-loss, not accuracy.
- Caveat: in the toy, the 0/1-label student is trained for a fixed 300 steps without early stopping, which flatters
  the soft-label arms at very small n.

## 3. Scaling: how close are we to the noise floor? (HW4)

Validation log-loss of narrow students trained from scratch, against the number of weights (from the pruning
controls), fitted as L = L_inf + a·N^(−α):

- **Feature MLP:**
  - Floor L_inf = 0.5991 with α = 0.67. The deployed 4.5k-weight model (0.6012) is within 0.002 of it.
  - More width would buy almost nothing. This is the same "students saturate" story that made a 4.7k-weight
    student match a much larger network (the large MLP is no better than the small one, 0.6560 vs 0.6566).
- **Mini-DeepLOB:**
  - Its curve has not flattened by 8.3k weights (α = 0.24, floor not identified).
  - With the raw book window, a larger student would still improve. This is consistent with Mini-DeepLOB beating
    DeepLOB, and it is a clear direction for future work.
- **More training data** (1 → 3 days) lowers test log-loss steadily for LightGBM and the MLPs, while logistic
  regression is flat. The bigger models are data-limited; logistic regression is model-limited.

## 4. Error analysis: where the models are right and wrong

Pooled test day and untouched days, 4.07M rows. Mini-DeepLOB / DeepLOB accuracy:

| Slice | Share of rows | Mini-DeepLOB | DeepLOB |
|---|---|---|---|
| Next move within 1 ms | 35% | **80.3%** | 79.9% |
| 1-10 ms | 17% | 63.9% | 64.1% |
| 10-100 ms | 20% | 58.4% | 58.6% |
| More than 100 ms | 28% | 54.8% | 54.8% |
| Spread 1 tick | 53% | 65.2% | 65.4% |
| Spread 2 ticks | 32% | **68.3%** | 67.6% |
| Spread 3+ ticks | 15% | 63.8% | 63.8% |
| 9:30-10:30 | 23% | 64.8% | 64.9% |
| 14:30-15:30 | 10% | 67.6% | 67.3% |

- **The most predictable moves are the fastest ones.** 35% of moves come within 1 ms of a book update, and the
  models predict those with 80% accuracy. Moves more than 100 ms away are barely predictable (55%).
  - This is the latency thesis seen from the accuracy side: most of the predictable signal expires within about
    1 ms.
  - DeepLOB, at 1.76 ms in PyTorch or 0.49 ms optimised, can't act on much of it in time; a 0.5-1.5 µs student can.
- **2-tick spreads are the most predictable slice (68%).** This is consistent with the PnL finding that quoting only
  at 2-tick spreads is where the money is.
- Accuracy rises through the day, from about 65% at the open to 67.5% in the afternoon. Stocks differ by under
  1 point.
- **The errors are balanced** (precision and recall for up and down are about 65-67% each), except DeepLOB's lean
  towards "up".
  - In trading terms (HW1's "which error is expensive"): a false "up" pulls the ask unnecessarily and forgoes
    spread; a missed "up" gets the ask picked off.
- **Acting only when confident** trades coverage for accuracy. Mini-DeepLOB with |P(up) − 0.5| > θ:

  | θ | Rows acted on | Accuracy |
  |---|---|---|
  | 0.1 | 63% | 72.6% |
  | 0.2 | 33% | 79.5% |
  | 0.3 | 13% | 86.2% |

  This is the confidence threshold in the PnL strategy. On the untouched days it did not pay at θ = 0.2, because
  skipping two-thirds of rows also gave up the spread on them.
