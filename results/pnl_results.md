# Base market-making PnL backtest

*2026-12-05. Code: `code/sim/pnl_backtest.py`. Raw numbers (incl. per-day values): `pnl/metrics.json`.
Figure: `pnl/pnl.png`. This is the first test of actual trading PnL; the earlier simulator (`sim/`) measured
"ticks saved" and isolated the latency effect without fills, spread capture or queue position.*

## Strategy and assumptions

- **Quote 1 lot (100 shares) at the best bid and the best ask** of QQQ, PYPL and NVDA, re-joining when the best price
  moves. Each model gives P(up) at every decision row; the maker pulls the ask if P(up) > 0.5 + θ, the bid if
  P(up) < 0.5 − θ. The decision lands after the model's inference latency (C runtime for the students, 27 µs
  LightGBM, 1.76 ms DeepLOB) plus its own infrastructure latency (swept 1 µs to 10 ms).
- **Fills from real displayed executions** (hidden-order trades excluded): we fill once the traded volume at our
  price exceeds the queue ahead of us. **Front (optimistic):** being fast puts us first when a new price level forms.
  **Back (pessimistic):** always behind the whole visible size. After a fill, or after pulling and re-quoting at the
  same price, we re-join at the back. Cancellations ahead of us are ignored (pessimistic).
- **PnL per fill** = half-spread earned − adverse move, marked out at the mid 1 s later, in cents per share; for a
  100-share lot cents/share summed = dollars. Optional 0.2¢/share maker rebate. No inventory carried (each fill is
  marked out independently), non-reactive replay, at most one fill per side per book update.
- **Baselines:** no model (always both sides), perfect predictor (knows the next move, zero inference time) and a
  **random predictor** (pulls a random side: quotes as little as the models but knows nothing).
- θ chosen per model on the validation day (Dec 11): θ = 0 (always pull one side) for every model.

## Results: untouched days (Dec 16-18 2025, Jun 12 2026), $ per day, 100-share lot, 3 stocks, 10 µs own latency

| | Front, no rebate | Front, 0.2¢ rebate | Back, no rebate | Back, 0.2¢ rebate | Fills/day (front) |
|---|---|---|---|---|---|
| No model | −51,996 | +382 | −11,437 | +3,347 | 261,890 |
| Random side (control) | −15,735 | +2,425 | −2,247 | +2,973 | 90,801 |
| Small MLP, distilled | −5,280 | +11,582 | −2,091 | +3,339 | 84,308 |
| Tiny conv, distilled | −4,899 | +11,998 | −2,291 | +3,225 | 84,482 |
| LightGBM | −2,691 | +14,368 | −2,043 | +3,421 | 85,294 |
| DeepLOB | −9,168 | +9,041 | −2,242 | +3,242 | 91,047 |
| Perfect predictor | +2,330 | +16,606 | +650 | +4,891 | 71,384 |

Day-to-day standard deviations are large (≈ $4-22k), but the paired comparisons below hold day by day.
Test day (Dec 12) results are in `pnl/metrics.json`; they show the same pattern at a larger scale (a busier day).

## What it shows

1. **Naive market making at the touch loses money at a 1 s mark-out.** The no-model maker earns 0.7-0.8¢ of spread
   per fill but loses 0.86-1.0¢ to adverse moves; only a maker rebate brings it near break-even.
2. **Most of the improvement from pulling quotes comes from quoting less.** The random control recovers 77% of the
   gap between no model and the models at the front of the queue, and almost all of it at the back. Any PnL claim
   must be made against this control, not against "no model".
3. **With a good queue position, the models' information is worth real money.** In the front-of-queue case the models
   beat the random control by $6.6k (DeepLOB) to $13k (LightGBM) per day on average; the small MLP beats it on all 4
   untouched days, the others on 3 of 4 (all lose to it on Dec 17). **The fast students beat DeepLOB on all 4 days**
   (−4.9k / −5.3k vs −9.2k on average): the latency effect, in dollars. Their value decays
   as own latency rises (tiny conv −4.8k at 1 µs to −13.8k at 10 ms), while DeepLOB is flat because it is already late.
   LightGBM has the best mean but the largest day-to-day spread.
4. **At the back of the queue, prediction adds nothing:** all models are level with the random control (≈ −$2.1k).
   When you are behind the whole visible queue, you are filled late and the next-move prediction no longer matters.
   Queue position, i.e. speed in the order-entry sense, matters more than the model.
5. **Even a perfect predictor of the next move barely profits without a rebate** (+$2.3k front, +$0.7k back). Knowing
   the direction of the next tick is not enough; profit at the touch needs queue position and rebates.

## Caveats

1 lot only, no inventory risk or limits, no market impact, cancellations ahead of us ignored, one-fill-per-update cap,
a fixed 1 s mark-out, 4 out-of-sample days. It is a base test to compare models fairly under the same rules, not an
estimate of achievable profit.

# Adding basic market-maker rules (2026-12-07)

Code: `pnl_backtest.py --enhanced` (rules tuned on validation) and `--ablation` (rules added one at a time with the
same fixed values for every model, nothing tuned). Raw numbers: `pnl/metrics_enhanced.json`,
`pnl/metrics_ablation.json`. Figures: `pnl/pnl_enhanced.png`, `pnl/pnl_ablation.png`.

**Rules** (on top of the base strategy):
- **Spread filter:** quote only when the spread is ≥ 2 ticks.
- **Volatility pause:** stop quoting when the mid moved more than its training-day 75th/90th percentile in the last
  100 ms.
- **Queue cap:** don't join a level with more than N shares visible ahead.
- **Confidence threshold:** pull a side only if |P(up) − 0.5| > θ.

## Ablation: untouched days, 10 µs, no rebate, $ per day (rules cumulative, same for every model)

| | base | + 2-tick spread | + vol. pause (q75) | + queue cap 500 | + θ = 0.2 |
|---|---|---|---|---|---|
| **Front:** no model | −51,996 | −8,892 | −5,566 | −5,044 | −5,044 |
| random side | −15,735 | −2,573 | −1,225 | −1,085 | −1,926 |
| Feature MLP | −5,280 | **+4,918** | +1,216 | +1,401 | −1,381 |
| Mini-DeepLOB | −4,899 | **+5,694** | +1,603 | +1,708 | −1,696 |
| LightGBM | −2,691 | **+8,039** | +1,337 | +1,544 | −1,168 |
| DeepLOB | −9,168 | +3,202 | +73 | +277 | −1,941 |
| perfect predictor | +2,330 | +5,843 | +1,946 | +1,893 | +1,893 |
| **Back:** no model | −11,437 | **+3,833** | +668 | +699 | +699 |
| random side | −2,247 | +2,270 | +478 | +498 | +608 |
| Feature MLP / Mini-DeepLOB | −2,091 / −2,291 | +2,694 / +2,586 | +777 / +907 | +804 / +920 | +792 / +912 |
| LightGBM / DeepLOB | −2,043 / −2,242 | +3,028 / +2,770 | +879 / +821 | +909 / +828 | +830 / +921 |

Test day (Dec 12, a busier, trendier day): every strategy except the perfect predictor stays negative under every rule
set. With the 2-tick filter, the models lose $0.6–4.4k per day against $8.6k for no model.

## What it shows

1. **One rule does almost all the work: quote only when the spread is ≥ 2 ticks.** At a 1-tick spread the half-spread
   (0.5¢) is smaller than the typical 1 s adverse move, so every fill loses on average. At 2+ ticks the spread earned
   (≈ 1.8¢/fill) covers it. With this rule alone, all four models are profitable on the untouched days in the
   front-of-queue case.
2. **With the spread filter, the latency result still holds, now in profit.** Front of queue:
   - The fast students and LightGBM make +$4.9–8.0k per day; DeepLOB, 1.8 ms late, makes +$3.2k.
   - The random control loses −$2.6k and no model loses −$8.9k.
   - The models' edge is lower adverse selection: 1.4–1.65¢ per fill against 1.9¢ for random.
3. **At the back of the queue, the model is useless once the spread filter is on.** Quoting both sides with no
   model (+$3.8k) beats every model (+$2.6–3.0k). Pulling a side gives up spread capture that, at the back, was
   never adversely selected enough to justify pulling.
4. **The other rules don't transfer from validation.** On the validation day the grid chose the volatility pause and
   θ = 0.2 for most models, but out of sample both cut profit (fewer fills, mostly the good ones). The
   validation-tuned "enhanced" strategy (`pnl_enhanced.png`) therefore does worse than the one-rule version: one
   tuning day over 900 settings overfits. The 2-tick filter was chosen on validation for every model and does
   transfer.
5. **The profit is fragile.** Per day, the 2-tick front-of-queue results for the models are:
   - Positive on Dec 16 and Dec 18 (Mini-DeepLOB loses $3.1k on Dec 17).
   - Dominated by Jun 12 2026 (+$13–33k for the models, −$27k for no model).
   - Negative on the test day.

   This is a direction worth showing, not a profitable strategy.

## Caveats

The base caveats apply:
- 1 lot, no inventory, cancellations ahead ignored, non-reactive replay.
- Fill rates at 2-tick spreads are probably optimistic: wide spreads are when other makers improve the price, and the
  replay does not let them do that in response to us.

## Optimised DeepLOB latency and bootstrap confidence intervals (2026-12-07)

**DeepLOB, optimised.** Batch-1 CPU latency of the same paper-size DeepLOB, measured with
`code/models/latency_deeplob_opt.py`:

| Runtime | Latency |
|---|---|
| PyTorch eager, 1 thread | 1,764 µs |
| ONNX Runtime, 1 thread | 751 µs |
| ONNX Runtime, 4 threads | **486 µs** (best) |
| ONNX Runtime dynamic int8 | 940–980 µs (slower) |
| torch.compile | 1,574 µs |

The ONNX output matches PyTorch to 1e-8. The students stay 300–1,000× faster: 0.5–1.5 µs in C.

**Bootstrap.** Script: `code/sim/pnl_bootstrap.py`; output: `pnl/bootstrap.json`; figure: `pnl/pnl_rules.png`.
- **Rule:** 2-tick spread, front of queue, 10 µs own latency, no rebate.
- **Blocks:** 30-minute blocks of each stock-day, 156 in all.
- **Resampling:** paired (the same blocks for every model), 10,000 resamples, percentile 95% CI.
- **Retraining:** none; saved predictions only.

| $/day, untouched days | mean | 95% CI |
|---|---|---|
| Feature MLP (0.5 µs) | +4,918 | [−91, +10,978] |
| Mini-DeepLOB (1.5 µs) | +5,694 | [+826, +12,469] |
| LightGBM (27 µs) | +8,039 | [+2,930, +14,798] |
| DeepLOB, ONNX Runtime (0.49 ms) | +4,828 | [+1,382, +8,966] |
| DeepLOB, PyTorch (1.76 ms) | +3,202 | [−982, +7,642] |
| Random side | −2,573 | [−9,331, +2,682] |
| No model | −8,892 | [−19,207, −401] |
| *Paired differences:* | | |
| each model − random | +5.8k to +10.6k | all exclude 0 |
| students − DeepLOB (1.76 ms) | +1.7k / +2.5k | [−4.3k, +7.8k] / [−3.4k, +9.2k] |
| LightGBM − DeepLOB (1.76 ms) | +4.8k | [−0.6k, +11.6k] |
| students − DeepLOB (0.49 ms) | +0.1k / +0.9k | include 0 |

**Reading:**
- Every model's quote-pulling has real information: it beats the random control significantly.
- The ordering "fast students above slow DeepLOB" is consistent, but it is **not significant on 4 days**. Optimising
  DeepLOB to 0.49 ms closes most of the gap.
- With Jun 12 left out, every model is within ±$1k/day of zero and no difference is significant.
- At the back of the queue, all models are positive (+$2.6–3.0k), but none beats no model.

This is a signal-to-noise limit of the short sample, not evidence against the latency effect. The latency simulator
and the accuracy-vs-latency results show that effect directly.
