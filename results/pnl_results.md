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
