# Live demo 1 (for the presentation): `trading.html`

**Opening.** If double-clicking opens the code, double-click `Open trading demo.command` instead, or right-click
`trading.html` → Open With → Google Chrome.

**Distillation scenes (A-D).** These are interactive and use only committed results (`distill_data.js`, built by
`python demo/build_distill_data.py`), so they work without market data.

- **A · Teacher → student.** An animated order book feeds DeepLOB and Mini-DeepLOB in slow motion (1 s on screen =
  1 ms of market time). A timeline shows the student answering at 1.5 µs and the price moving before DeepLOB answers
  at 1.76 ms. Use "New book update" to draw a new case.
- **B · Soft labels.** 100 identical-looking moments flip like coins (65% up), set against the teacher's steady odds.
  Includes the toy experiment with a training-size slider and the binary vs 3-class result: label denoising, not dark
  knowledge.
- **C · Methods.** Click any of the eight distillation methods to see an animated schematic and its measured gain;
  temperature has a τ slider comparing 2 and 3 classes.
- **D · Compress.** A pruning slider (lottery-ticket accuracy curve), an int8 toggle with C latency, and "remove the
  100 most important weights" vs 100 random.

- **E · Bigger model.** The same ideas on an ensemble of 9M-weight transformers, from a separate project forecasting a
  short-horizon binary prediction market. It shows the 12-transformer + 6-tree ensemble distilled into one same-size
  student, which keeps 98.6% of the 1 s signal. A toggleable seesaw asks "is the speed worth it?": on Nasdaq speed
  wins, while on the prediction market the ensemble's accuracy lead is worth about 5× the student's 0.7 ms head start.
  It also lists the repeated lessons (pruning, int8, fine-tuning). Only summary numbers are shown (IC, latency,
  parameter counts); nothing from that project's data, strategy or P&L.

Keys: A-E and 1-4 jump to a scene, ← / → step through all nine.

# Trading scenes (1-4): a three-act trading replay

Open `demo/trading.html` in a browser (double-click; no server or internet needed). It replays a two-minute QQQ window from a
held-out day through the same simulator as the PnL backtest (`code/sim/pnl_backtest.py`): front-of-queue fills from real
displayed trades, a 1 s mark-out, a 100-share lot and 10 µs of network latency on top of each model's own inference time.

1. **The naive market maker** quotes at the best bid and ask all the time. The fills are shown live: green means it earned
   the spread, red means it was picked off. The cumulative PnL falls.
2. **Add a model: speed matters.** Each model pulls the quote about to be run over after its own latency: Feature MLP
   0.5 µs, Mini-DeepLOB 1.5 µs, LightGBM 27 µs, DeepLOB 1.76 ms. Each lane is one strategy's fills. The side panel
   shows how many price moves came before each model could act.
3. **The race.** Only quote when the spread is at least 2 ticks: live cumulative PnL with a leaderboard.
4. **Over 4 untouched days.** The full backtest result, with 95% bootstrap confidence intervals, and an honest note on
   how noisy single windows are.

**Controls**

| Input | Action |
|---|---|
| Space | Play / pause |
| 1-4 or ← / → | Switch act |
| R | Restart |
| Speed menu | Replay speed |
| Progress bar | Click to seek |
| URL `trading.html#act=2&t=60` | Jump to an act and a time |

**Choosing the window.** The window is picked to be representative, not the best. Among the two-minute windows on
Dec 16-18 whose ordering matches the 4-day result, it is the one with the median student PnL. Jun 12 is excluded
because it carries most of the 4-day profit. Act 4 reports how often each ordering happens across all windows.

Build the data (real Nasdaq data, git-ignored because there is no redistribution licence):

```bash
python demo/build_trading_demo.py      # -> demo/trading_data_real.js (about 2 minutes)
```

The builder re-simulates the chosen window with a fill-recording copy of the backtest simulator. It asserts that the
per-strategy totals match the backtest exactly.

# Live demo 2: `index.html`, latency vs adverse selection

Open `index.html` in a browser (double-click; no server or internet needed). It replays a short window of
held-out QQQ data: at every book update each model predicts the next mid-price move and pulls the quote about
to be run over, and the pull lands after the model's inference time plus your own infrastructure latency.

- **Own infrastructure latency slider** (1 µs to 100 ms, log scale): every lane re-scores instantly.
- **Rival:** a competitor reacting 10 or 50 µs after the same update takes correct opportunities first.
- **Panels:** bid/ask replay; cumulative ticks saved vs a market maker with no model; "anatomy" of the latest
  move (when each model's pull lands vs when the price moved, log time); scoreboard.
- **Keys / URL:** space bar plays and pauses; `index.html#t=60&infra=0.05` jumps to 60 s at 50 µs.

Scoring is the same as `code/sim/latency_sim.py`: +1 tick if right and in time, −0.5 if wrong and in time,
0 if the move came first. 1 lot, non-reactive replay, no queue position or fees.

## Data

`demo_data.js` is a **synthetic placeholder** (the page shows a red "SYNTHETIC" badge). Real windows are written
to `demo_data_real.js`, which the page loads instead when it exists. That file is git-ignored: the Nasdaq sample
files carry no redistribution licence, so real market data stays out of the public repository. Build it locally:

```bash
python demo/build_demo_data.py --day 2025-12-16 --symbol QQQ --minutes 2            # busiest 2-minute window
python demo/build_demo_data.py --day 2025-12-16 --symbol QQQ --start 10:31:00       # a chosen window
```

Inference latencies come from `results/runtime/c_latency.json` (C runtime) when present, otherwise from the
TorchScript measurements in `results/latency/latency.json`.
