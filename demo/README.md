# Live demo: Kalshi BTC live-trading replay

Open `demo/kalshi/index.html` in Chrome (double-click it, or `open -a "Google Chrome" demo/kalshi/index.html`).
No server, no install: the page, its small drawing engine and the replay data are all in `demo/kalshi/`.

This is the demo shown in the presentation. It replays a live trading strategy on Kalshi's 15-minute bitcoin
up/down contracts, driven by a 36.6M-weight forecasting ensemble and by its distilled 9M-weight student.

1. **Architecture.** What one network of the ensemble reads (slow and fast order-book / price-feed data, static
   contract features), how the branches combine, and how the ensemble is distilled into one student.
   Details of the inputs are generalised here.
2. **What you are about to see.** The comparison, with the headline numbers.
3. **One market, slowly then faster** (Nov 29, 22:30-22:45 ET): forecasts, resting quotes, fills and fill quality
   (1 s and 10 s markouts) for each setup. 1× for 10 s, then accelerating; about 25 s in total.
4. **Nov 29 and Nov 30 side by side:** fill quality and settled P&L for 5 ms joins vs native 1 ms decisions,
   with and without the student's faster cancels. The side panel compounds the two days.
5. **Summary:** every configuration, ensemble and student.

Controls: Continue / OK to advance, "Skip to the market" if short of time, Next ▸ to jump a stage, Pause, Restart.

Results are % of the account. Nov 29 covers the full day (91 markets); Nov 30 covers the morning window (51 markets)
for which 1 ms recordings exist. The underlying market data and strategy code are private and not included.
