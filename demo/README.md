# Live demo: latency vs adverse selection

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
