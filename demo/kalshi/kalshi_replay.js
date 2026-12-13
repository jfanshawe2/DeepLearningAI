// Kalshi BTC live replay (public copy, architecture details generalised). Runs in demo/kalshi/index.html.
// Phase 1 (if tick data exists): one 15-minute market, slow at first (forecasts, quotes, book, fills), speeding up.
// Phase 2: run through Nov 29 and Nov 30 (both models' cumulative P&L), then the luck-vs-skill breakdown.
(() => {
  const K = window.KALSHI_LIVE;
  if (!K || !window.INTRO) return;
  const { text, rrect, COL, FONT } = INTRO.h;
  const ENS = "#e5484d", STU = "#eda100", BTC = "#3d8bfd", GRIDC = "#2a2c30";
  if (K.market_f30 && K.cfgs_f30) { K.market = K.market_f30; K.cfgs = K.cfgs_f30; }   // f30 strategy market view when available
  const M = K.market && K.market.t ? K.market : null;          // tick-level market view (optional)
  // setups shown: list of {key, label, long, color, dash, lw}; the old two-config format is adapted
  const CF = K.cfgs || [Object.assign({ color: ENS, dash: [], lw: 2.2 }, K.configs.a), Object.assign({ color: STU, dash: [5, 3], lw: 1.8 }, K.configs.b)];
  if (M && !M.c) M.c = { [CF[0].key]: { f1: M.f1_ens, fair: M.fair_ens, qbid: M.qbid_ens, qask: M.qask_ens, inv: M.inv_ens, state: M.state_ens },
                         [CF[1].key]: { f1: M.f1_stu, fair: M.fair_stu, qbid: M.qbid_stu, qask: M.qask_stu, inv: M.inv_stu, state: M.state_stu } };
  if (M) for (const f of M.fills) if (f[1] === "ensemble") f[1] = CF[0].key; else if (f[1] === "student") f[1] = CF[1].key;
  const MC = M ? CF.filter(c => M.c[c.key]) : [];
  const MSTART = M ? Math.max(M.t[0], (M.fills.length ? Math.min(...M.fills.map(f => f[0])) : M.t[0]) - 6) : 0;   // open 6 s before the first fill                 // setups with tick data
  const cfgOf = k => CF.find(c => c.key === k) || CF[0];
  const GW = K.fullday ? Object.assign({ step2: true, run: K.fullday.regular,
                                          rows: [["m1", "markout1", "Fill quality over 1 s: each fill closed out 1 s later (immediate pick-offs)"],
                                                 ["skill", "closeout", "Fill quality over 10 s (10 s markout)"],
                                                 ["regular", "regular", "Settled P&L (both days shown: compounded in the readout)"]] }, K.fullday)
                       : { cfgs: CF, closeout: K.closeout, regular: K.regular, run: K.run, windows: K.windows };
  const GF = K.full ? Object.assign({ full: true }, K.full) : null;                                            // full days, ensemble vs student, no 1 ms cancels
  // speed schedule for the market view: [market seconds from, speed]
  const RAMP = [[0, 1], [50, 2], [80, 5], [150, 20], [400, 60]];
  const RUN_SECONDS = 26;                                       // real seconds for the two-day run-through
  let S = {};

  const fmtT = h => { const hh = h >= 24 - 1e-6 && h < 24.01 ? 24 : Math.floor(h) % 24, mm = Math.floor((h % 1) * 60); return `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`; };
  const usd = v => (v < 0 ? "−$" : "+$") + Math.abs(v).toFixed(v !== 0 && Math.abs(v) < 10 ? 2 : 0);
  const EQUITY = 600;
  const pct = v => (v < 0 ? "−" : "+") + Math.abs(100 * v / EQUITY).toFixed(Math.abs(100 * v / EQUITY) < 10 ? 2 : 1) + "%";
  const at = (arr, ts, t) => { let lo = 0, hi = ts.length; while (lo < hi) { const m = (lo + hi) >> 1; if (ts[m] <= t) lo = m + 1; else hi = m; } return lo ? arr[lo - 1] : arr[0]; };
  const idx = (ts, t) => { let lo = 0, hi = ts.length; while (lo < hi) { const m = (lo + hi) >> 1; if (ts[m] <= t) lo = m + 1; else hi = m; } return Math.max(0, lo - 1); };
  const speedAt = () => { const r_ = S.mreal || 0; return r_ < 10 ? 1 : Math.min(150, Math.exp(0.39 * (r_ - 10))); };   // 1x for 10 s, then accelerate

  function style(ctx) { ctx.lineJoin = "round"; }

  // ------------------------------------------------------------------ market view (tick data)
  const STATE_COL = { both: "#2fbf71", bid: "#1f9e89", ask: "#d9822b", off: "#24272b" };
  const STOP = 840;                                             // quoting stops; P&L after this (carry) does not count
  if (M) {
    for (const cf of MC) {
      const fl = M.fills.filter(f => f[1] === cf.key).sort((x, y) => x[0] - y[0]);
      let j = 0, cash = 0, inv = 0, frozen = null;
      M.c[cf.key].pnl = M.t.map((t, k) => {         // skill P&L: each fill closed out at the mid 10 s later (no inventory luck)
        while (j < fl.length && fl[j][0] <= t) { const f = fl[j++]; cash += f[6] * f[4] / 100; }
        if (t >= STOP) { if (frozen == null) frozen = cash; return frozen; }
        return cash;
      });
    }
  }
  function drawMarket(ctx, r, mt, panel) {
    const W = r.width, H = r.height, L = 70, R = W - 24, n = M.t.length, t0 = M.t[0], t1 = M.end;
    const target = Math.min(t1 - t0, 36 * Math.max(1, speedAt(mt)));          // window widens as we speed up
    S.win = S.win ? S.win + (target - S.win) * 0.05 : target;
    const w = S.win, a = Math.max(t0, Math.min(mt - w * 0.85, t1 - w)), b = a + w;
    const X = t => L + (R - L) * (t - a) / (b - a);
    const i = idx(M.t, mt), k0 = idx(M.t, a), stride = Math.max(1, Math.floor((i - k0) / 700));
    const series = (arr, Y, color, lw, dash, gaps) => { if (!arr) return; ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.setLineDash(dash || []); ctx.beginPath(); let st = false;
      for (let k = k0; k <= i; k += (k + stride <= i ? stride : 1)) { const v = arr[k]; if (v == null) { st = false; continue; } const x = X(M.t[k]), y = Y(v);
        if (!st) { ctx.moveTo(x, y); st = true; } else if (gaps === "step") { ctx.lineTo(x, Y(arr[k - 1] ?? v)); ctx.lineTo(x, y); } else ctx.lineTo(x, y); }
      ctx.stroke(); ctx.setLineDash([]); };
    // ---- panel 1: the predictions (1 s forecast of the mid move)
    const y1 = 34, h1 = H * 0.2;
    let fm = 1.5; for (let k = k0; k <= i; k++) fm = Math.max(fm, Math.abs(M.f1_ens[k] || 0), Math.abs(M.f1_stu[k] || 0));
    fm = Math.min(fm * 1.15, 6);
    const Y1 = v => y1 + h1 * (1 - (v + fm) / (2 * fm));
    text(M.sig2 === "student" ? "1 s forecast of the YES mid move (¢): ensemble (solid) vs student (dashed)" : M.sig2 === "f30" ? "Ensemble forecasts of the YES mid move (¢): 1 s (solid) and 30 s (dashed, the exit gate)" : (K.cancelMode ? "Cancel signal: 1 s forecast of the YES mid move (¢): ensemble (base) vs student" : "Prediction: 1 s forecast of the YES mid move (¢)"), L, y1 - 12, { w: 650, s: 13, c: COL.ink });
    ctx.strokeStyle = GRIDC; ctx.beginPath(); ctx.moveTo(L, Y1(0)); ctx.lineTo(R, Y1(0)); ctx.stroke();
    for (const v of [-fm * 0.66, fm * 0.66]) text((v > 0 ? "+" : "") + v.toFixed(1), L - 6, Y1(v) + 4, { s: 10, c: COL.muted, a: "right" });
    series(M.f1_ens, Y1, ENS, 2); series(M.f1_stu, Y1, STU, 1.6, [5, 3]);
    // ---- state ribbons (when each model is willing to quote)
    const yr = y1 + h1 + 10;
    MC.map(c => [c.label, M.c[c.key].state, c.color]).forEach(([nm, st, colr], j) => {
      const yy = yr + j * 13; ctx.fillStyle = STATE_COL.off; ctx.fillRect(X(Math.max(a, M.t[0])), yy, X(mt) - X(Math.max(a, M.t[0])), 10);
      text(nm, L - 6, yy + 9, { s: 10, c: colr, a: "right" });
      for (let k = k0; k <= i; k++) { if (st[k] === "off") continue; const x = X(M.t[k]), x2 = k < i ? X(M.t[k + 1]) : X(mt); ctx.fillStyle = STATE_COL[st[k]] || STATE_COL.off; ctx.fillRect(x, yy, Math.max(1, x2 - x + 0.5), 10); }
    });
    // ---- panel 2: the market and our quotes
    const y2 = yr + MC.length * 13 + 34, h2 = H * 0.36 - (MC.length - 2) * 13;
    let lo2 = 100, hi2 = 0; for (let k = k0; k <= i; k++) { if (M.bid[k] != null) lo2 = Math.min(lo2, M.bid[k]); if (M.ask[k] != null) hi2 = Math.max(hi2, M.ask[k]); }
    lo2 = Math.max(0, lo2 - 3); hi2 = Math.min(100, hi2 + 3); if (hi2 - lo2 < 8) { const c = (hi2 + lo2) / 2; lo2 = c - 4; hi2 = c + 4; }
    const Y2 = v => y2 + h2 * (1 - (v - lo2) / (hi2 - lo2));
    text(`YES contract (¢): book, forecast-adjusted mid, our resting quotes, fills${M.strike ? ` · strike $${M.strike.toLocaleString(undefined, { maximumFractionDigits: 0 })}` : ""}`, L, y2 - 12, { w: 650, s: 13, c: COL.ink });
    const gs = Math.max(1, Math.round((hi2 - lo2) / 6));
    for (let v = Math.ceil(lo2 / gs) * gs; v <= hi2; v += gs) { ctx.strokeStyle = GRIDC; ctx.beginPath(); ctx.moveTo(L, Y2(v)); ctx.lineTo(R, Y2(v)); ctx.stroke(); text(v + "¢", L - 6, Y2(v) + 4, { s: 10, c: COL.muted, a: "right" }); }
    ctx.fillStyle = "rgba(170,170,170,0.16)"; ctx.beginPath();
    for (let k = k0; k <= i; k += (k + stride <= i ? stride : 1)) { const x = X(M.t[k]); k === k0 ? ctx.moveTo(x, Y2(M.ask[k])) : ctx.lineTo(x, Y2(M.ask[k])); }
    for (let k = i; k >= k0; k -= (k - stride >= k0 ? stride : 1)) ctx.lineTo(X(M.t[k]), Y2(M.bid[k]));
    ctx.fill();
    series(M.bid, Y2, "#81c995", 1, null, "step"); series(M.ask, Y2, "#ef9a9a", 1, null, "step");
    const seenFair = new Set();
    for (const c of MC) { const fa = M.c[c.key].fair; if (fa && !seenFair.has(fa)) { seenFair.add(fa); series(fa, Y2, c.color, c.lw - 0.4, c.dash); } }
    MC.forEach((c, j) => { const qw = [3.2, 1.6, 1.6][j] || 1.4, qd = [null, [3, 3], [1, 3]][j] || [1, 3];
      series(M.c[c.key].qbid, Y2, "#2fbf71", qw, qd, "step"); series(M.c[c.key].qask, Y2, "#ef5350", qw, qd, "step"); });
    let flash = null;
    for (const f of M.fills) {
      if (f[0] > mt || f[0] < a) continue;
      const age = mt - f[0], big = age < 0.8 * speedAt(mt), x = X(f[0]) + 6 * (MC.findIndex(c => c.key === f[1]) - (MC.length - 1) / 2), y = Y2(f[3]);
      ctx.fillStyle = f[6] >= 0 ? "#2fbf71" : "#ef5350"; ctx.strokeStyle = cfgOf(f[1]).color; ctx.lineWidth = 2;
      const rr = big ? 10 : 5.5; ctx.beginPath();
      if (f[2] === "buy") { ctx.moveTo(x, y + 2); ctx.lineTo(x - rr, y + 2 + rr * 1.4); ctx.lineTo(x + rr, y + 2 + rr * 1.4); }
      else { ctx.moveTo(x, y - 2); ctx.lineTo(x - rr, y - 2 - rr * 1.4); ctx.lineTo(x + rr, y - 2 - rr * 1.4); }
      ctx.closePath(); ctx.fill(); ctx.stroke();
      if (big) flash = f;
    }
    // ---- panel 3: inventory (left) and P&L (right)
    const y3 = y2 + h2 + 40, h3 = Math.max(50, H - y3 - 34), mid = (L + R) / 2;
    const Xl = t => L + (mid - 30 - L) * (t - a) / (b - a), Xr = t => mid + 40 + (R - mid - 40) * (t - a) / (b - a);
    let im = 5; for (const c of MC) for (let k = k0; k <= i; k++) im = Math.max(im, Math.abs(M.c[c.key].inv[k] || 0)); im *= 1.15;
    const Y3 = v => y3 + h3 * (1 - (v + im) / (2 * im));
    let pl = 1, ph = 1; for (const c of MC) for (let k = k0; k <= i; k++) { pl = Math.min(pl, M.c[c.key].pnl[k]); ph = Math.max(ph, M.c[c.key].pnl[k]); }
    const pad = Math.max(1, (ph - pl) * 0.15); pl -= pad; ph += pad;
    const Y4 = v => y3 + h3 * (1 - (v - pl) / (ph - pl));
    text("Inventory (YES contracts)", L, y3 - 10, { w: 650, s: 13, c: COL.ink });
    text("Fill quality (10 s markout), %", mid + 40, y3 - 10, { w: 650, s: 13, c: COL.ink });
    ctx.strokeStyle = GRIDC; ctx.beginPath(); ctx.moveTo(L, Y3(0)); ctx.lineTo(mid - 30, Y3(0)); ctx.moveTo(mid + 40, Y4(0)); ctx.lineTo(R, Y4(0)); ctx.stroke();
    for (const v of [pl + pad * 0.6, 0, ph - pad * 0.6]) text(v === 0 ? "0%" : pct(v), mid + 34, Y4(v) + 4, { s: 10, c: COL.muted, a: "right" });
    const sub = (arr, X_, Y_, color, lw, dash) => { ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.setLineDash(dash || []); ctx.beginPath(); let st = false;
      let prev = null;
      for (let k = k0; k <= i; k += (k + stride <= i ? stride : 1)) { const v = arr[k]; if (v == null) continue; const x = X_(M.t[k]), y = Y_(v); if (!st) { ctx.moveTo(x, y); st = true; } else { ctx.lineTo(x, Y_(prev ?? v)); ctx.lineTo(x, y); } prev = v; }
      ctx.stroke(); ctx.setLineDash([]); };
    for (const c of MC) { sub(M.c[c.key].inv, Xl, Y3, c.color, c.lw - 0.2, c.dash); sub(M.c[c.key].pnl, Xr, Y4, c.color, c.lw, c.dash); }
    // quoting stops at 840 s: everything after it is carry to settlement and does not count
    if (STOP >= a && STOP <= b) {
      ctx.strokeStyle = "#8a8984"; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(X(STOP), y1); ctx.lineTo(X(STOP), y2 + h2); ctx.moveTo(Xl(STOP), y3); ctx.lineTo(Xl(STOP), y3 + h3); ctx.moveTo(Xr(STOP), y3); ctx.lineTo(Xr(STOP), y3 + h3); ctx.stroke(); ctx.setLineDash([]);
      text("quoting stops (840 s): carry after this doesn't count", X(STOP) - 6, y2 + 14, { s: 11, c: "#b9b8b1", a: "right" });
    }
    // cursor, clock
    ctx.strokeStyle = BTC; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(mt), y1); ctx.lineTo(X(mt), y2 + h2); ctx.moveTo(Xl(mt), y3); ctx.lineTo(Xl(mt), y3 + h3); ctx.moveTo(Xr(mt), y3); ctx.lineTo(Xr(mt), y3 + h3); ctx.stroke();
    const left = Math.max(0, t1 - mt);
    text(`${M.close_et} ET market settles in ${Math.floor(left / 60)}:${String(Math.floor(left % 60)).padStart(2, "0")}`, R, y1 - 12, { w: 700, s: 14, c: COL.ink, a: "right" });
    // side readout
    const c = v => v == null ? "—" : (+v).toFixed(1) + "¢", sg = v => v == null ? "—" : ((v > 0 ? "+" : "") + (+v).toFixed(2) + "¢");
    const stl = s => ({ both: "quoting both", bid: "bid only", ask: "ask only", off: "not quoting" })[s] || s;
    const cols = (fn) => MC.map(cf => `<b>${fn(M.c[cf.key], cf)}</b>`).join("");
    const nf = cf => M.fills.filter(f => f[0] <= mt && f[1] === cf.key).length;
    panel.querySelector("#kRead").innerHTML =
      `<div class="kgrid" style="grid-template-columns:1.1fr ${"1fr ".repeat(MC.length)}"><span>YES bid / ask</span><b style="grid-column:span ${MC.length}">${c(M.bid[i])} / ${c(M.ask[i])}</b>` +
      `<span></span>${MC.map(cf => `<b style="color:${cf.color}">${cf.label}</b>`).join("")}` +
      `<span>1 s forecast</span>${cols(m => sg(m.f1[i]))}` +
      `<span>state</span>${cols(m => stl(m.state[i]))}` +
      `<span>our bid</span>${cols(m => c(m.qbid[i]))}` +
      `<span>our ask</span>${cols(m => c(m.qask[i]))}` +
      `<span>inventory</span>${cols(m => m.inv[i] == null ? "—" : (+m.inv[i]).toFixed(1))}` +
      `<span>fills</span>${cols((m, cf) => nf(cf))}` +
      `<span>1 s markout</span>${cols((m, cf) => pct(M.fills.reduce((q, f) => q + (f[0] <= mt && f[0] < STOP && f[1] === cf.key ? f[5] * f[4] / 100 : 0), 0)))}` +
      `<span>10 s markout${mt >= STOP ? " · final" : ""}</span>${cols(m => pct(m.pnl[i]))}</div>` +
      (flash ? `<div style="margin-top:8px;padding:6px 8px;border-radius:6px;background:${flash[6] >= 0 ? "#1f5c3d" : "#5c1f1f"};font-size:13px">
        <b>${cfgOf(flash[1]).label} ${flash[2] === "buy" ? "bought" : "sold"} ${flash[4].toFixed(1)} @ ${flash[3]}¢</b>${flash[7] ? " (race fill)" : ""}: price moved ${flash[6] >= 0 ? "our way" : "against us"} ${Math.abs(flash[6]).toFixed(1)}¢ over 10 s</div>` : "");
  }

  // ------------------------------------------------------------------ architecture (first screen): what each network reads, animated
  const hash = (a, b) => { const v = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453; return v - Math.floor(v); };
  function drawArch(ctx, r, tt) {
    const W = r.width, H = r.height, t = tt - (S.archT0 ?? (S.archT0 = tt));
    const show = k => Math.max(0, Math.min(1, (t - k * 0.6) / 0.6));
    const BL = "#4f8cff", GR = "#38c172", PU = "#a78bfa", CY = "#22d3ee", OR = "#f59e0b", RD = "#ef4444", YE = "#eab308";
    const panelBox = (x, y, w, h, col, title, sub, a) => {
      ctx.globalAlpha = a;
      ctx.save(); ctx.shadowColor = col; ctx.shadowBlur = 18 + 6 * Math.sin(t * 2); rrect(x, y, w, h, 12, "#14161a"); ctx.restore();
      ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.roundRect(x, y, w, h, 12); ctx.stroke();
      text(title, x + 14, y + 24, { w: 800, s: 15, c: "#fff" });
      if (sub) text(sub, x + 14, y + 43, { s: 12, c: COL.muted });
    };
    const flow = (a, x1, y1, x2, y2, col, n = 4) => {
      if (!a) return; ctx.globalAlpha = a;
      const g = ctx.createLinearGradient(x1, y1, x2, y2); g.addColorStop(0, col + "22"); g.addColorStop(1, col + "aa");
      ctx.strokeStyle = g; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      for (let q = 0; q < n; q++) { const f = (t * 0.7 + q / n) % 1; const px = x1 + (x2 - x1) * f, py = y1 + (y2 - y1) * f;
        ctx.save(); ctx.shadowColor = col; ctx.shadowBlur = 12; ctx.fillStyle = col; ctx.beginPath(); ctx.arc(px, py, 3.5, 0, 7); ctx.fill(); ctx.restore(); }
    };
    const heat = (x, y, w, h, rows, cols, speed, col) => {                    // scrolling data strip: newest column on the right
      const cw = w / cols, rh = h / rows, sh = Math.floor(t * speed), fr = t * speed - sh;
      for (let c = 0; c <= cols; c++) for (let q = 0; q < rows; q++) {
        const v = hash(q, c + sh); ctx.fillStyle = col; ctx.globalAlpha *= 1; const a0 = ctx.globalAlpha;
        ctx.globalAlpha = a0 * (0.12 + 0.75 * v * v); ctx.fillRect(x + (c - fr) * cw, y + q * rh, cw - 1, rh - 1); ctx.globalAlpha = a0;
      }
    };
    text("One network of the ensemble: what it reads and how", 40, 38, { w: 800, s: 22, c: "#fff" });
    text("It forecasts the YES price seconds ahead, many times a second", 40, 61, { s: 14, c: COL.muted });
    const c1 = 40, c2 = Math.round(W * 0.30), c3 = Math.round(W * 0.56), c4 = Math.round(W * 0.775);
    const bw1 = c2 - c1 - 46, bw2 = c3 - c2 - 46, bw3 = c4 - c3 - 46, bw4 = W - c4 - 30;
    const y1 = 88, y2 = 232, y3 = 376, bh = 126;

    // ---- inputs
    let a = show(0);
    if (a) {
      panelBox(c1, y1, bw1, bh, BL, "Slow data · recent minutes", "order book and external price feeds", a);
      ctx.save(); ctx.beginPath(); ctx.rect(c1 + 12, y1 + 54, bw1 - 24, bh - 64); ctx.clip(); heat(c1 + 12, y1 + 54, bw1 - 24, bh - 64, 10, 40, 1.0, BL); ctx.restore();
      panelBox(c1, y2, bw1, bh, GR, "Fast data · recent seconds", "the same sources, finer grain", a);
      ctx.save(); ctx.beginPath(); ctx.rect(c1 + 12, y2 + 54, bw1 - 24, bh - 64); ctx.clip(); heat(c1 + 12, y2 + 54, bw1 - 24, bh - 64, 10, 40, 10, GR); ctx.restore();
      panelBox(c1, y3, bw1, bh + 26, PU, "Static features", "contract state and slow-moving context", a);
      const labs = ["time to expiry", "distance to strike", "volatility", "recent moves", "slow context"];
      labs.forEach((l, k) => { const v = 0.35 + 0.5 * (0.5 + 0.5 * Math.sin(t * (0.3 + 0.15 * k) + k)), yy = y3 + 60 + k * 17;
        text(l, c1 + 14, yy + 9, { s: 11, c: "#cfc6f5" }); ctx.globalAlpha = a; rrect(c1 + 128, yy, (bw1 - 144) * v, 10, 3, PU); });
    }
    // ---- encoders
    a = show(1);
    flow(a, c1 + bw1 + 3, y1 + bh / 2, c2 - 5, y1 + bh / 2, BL);
    flow(a, c1 + bw1 + 3, y2 + bh / 2, c2 - 5, y2 + bh / 2, GR);
    if (a) {
      panelBox(c2, y1, bw2, bh, BL, "Transformer / TCN", "tokens over the recent past, sees only the past", a);
      const nT = 10, tx0 = c2 + 18, tw = (bw2 - 36) / nT, ty = y1 + bh - 26, last = nT - 1;
      for (let k = 0; k < nT; k++) { ctx.globalAlpha = a * (0.35 + 0.65 * (k / last)); rrect(tx0 + k * tw, ty, tw - 5, 14, 3, BL); }
      for (let k = 0; k < last; k++) {                                       // attention arcs from the newest token to the past
        const w_ = 0.5 + 0.5 * Math.sin(t * 2.2 + k * 1.3); ctx.globalAlpha = a * (0.15 + 0.7 * w_ * w_);
        const xa = tx0 + k * tw + (tw - 5) / 2, xb = tx0 + last * tw + (tw - 5) / 2;
        ctx.strokeStyle = CY; ctx.lineWidth = 1 + 2 * w_; ctx.beginPath(); ctx.moveTo(xb, ty); ctx.quadraticCurveTo((xa + xb) / 2, ty - 18 - (xb - xa) * 0.18, xa, ty); ctx.stroke();
      }
      panelBox(c2, y2, bw2, bh, GR, "GRU", "short-horizon branch", a);
      const nC = 6, gx0 = c2 + 22, gw = (bw2 - 44) / nC, gy = y2 + 72, act = Math.floor(t * 4) % nC;
      for (let k = 0; k < nC; k++) {
        ctx.globalAlpha = a; const on = k === act;
        ctx.save(); if (on) { ctx.shadowColor = GR; ctx.shadowBlur = 16; } rrect(gx0 + k * gw, gy, gw - 14, 30, 6, on ? GR : "#1f3b2b"); ctx.restore();
        if (k < nC - 1) { ctx.strokeStyle = "#6fcf97"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(gx0 + k * gw + gw - 14, gy + 15); ctx.lineTo(gx0 + (k + 1) * gw, gy + 15); ctx.stroke(); }
      }
      text("memory carried step to step →", gx0, gy + 46, { s: 11, c: "#9fe0b8" });
    }
    // ---- MLP
    a = show(2);
    flow(a, c2 + bw2 + 3, y1 + bh / 2, c3 - 5, y1 + 90, BL, 3);
    flow(a, c2 + bw2 + 3, y2 + bh / 2, c3 - 5, y2 + bh / 2, GR, 3);
    flow(a, c1 + bw1 + 3, y3 + bh / 2 + 13, c3 - 5, y3 + 40, PU, 5);
    if (a) {
      const mh = y3 + bh + 26 - (y1 + 40);
      panelBox(c3, y1 + 40, bw3, mh, "#94a3b8", "Combine → MLP", "all branches combined", a);
      const layers = [8, 6, 4], lx = k => c3 + 30 + k * (bw3 - 60) / 2, ly = (n, q) => y1 + 120 + (mh - 120) * (q + 0.5) / n;
      for (let k = 0; k < 2; k++) for (let q = 0; q < layers[k]; q++) for (let p_ = 0; p_ < layers[k + 1]; p_++) {
        const v = 0.5 + 0.5 * Math.sin(t * 3 + q * 1.7 + p_ * 2.3 + k); ctx.globalAlpha = a * 0.08 + a * 0.35 * v * v;
        ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(lx(k), ly(layers[k], q)); ctx.lineTo(lx(k + 1), ly(layers[k + 1], p_)); ctx.stroke();
      }
      layers.forEach((n, k) => { for (let q = 0; q < n; q++) { const v = 0.5 + 0.5 * Math.sin(t * 2.5 + q * 2.1 + k * 1.1);
        ctx.globalAlpha = a; ctx.save(); ctx.shadowColor = "#e2e8f0"; ctx.shadowBlur = 10 * v; ctx.fillStyle = `rgba(226,232,240,${0.3 + 0.7 * v})`;
        ctx.beginPath(); ctx.arc(lx(k), ly(n, q), 7, 0, 7); ctx.fill(); ctx.restore(); } });
    }
    // ---- heads
    a = show(3);
    flow(a, c3 + bw3 + 3, y2 + bh / 2, c4 - 5, y2 + bh / 2, OR);
    if (a) {
      const hh = y3 + bh + 26 - (y1 + 40);
      panelBox(c4, y1 + 40, bw4, hh, OR, "Forecast heads", "several horizons and targets", a);
      const hz = ["1 s", "5 s", "10 s", "30 s", "60 s"], mid = y1 + 40 + hh * 0.55, bwid = (bw4 - 50) / hz.length;
      ctx.globalAlpha = a; ctx.strokeStyle = "#555"; ctx.beginPath(); ctx.moveTo(c4 + 18, mid); ctx.lineTo(c4 + bw4 - 18, mid); ctx.stroke();
      hz.forEach((h, k) => { const v = Math.sin(t * (1.6 - 0.25 * k) + k * 0.9) * (0.35 + 0.13 * k), x = c4 + 25 + k * bwid, hgt = v * hh * 0.33;
        ctx.globalAlpha = a; ctx.save(); if (k === 0) { ctx.shadowColor = OR; ctx.shadowBlur = 16; }
        rrect(x, Math.min(mid, mid - hgt), bwid - 12, Math.abs(hgt), 4, v >= 0 ? (k === 0 ? OR : "#b9781a") : (k === 0 ? "#f87171" : "#9b3b3b")); ctx.restore();
        text(h, x + (bwid - 12) / 2, y1 + 40 + hh - 14, { s: 12, c: k === 0 ? "#fff" : COL.muted, a: "center", w: k === 0 ? 800 : 400 }); });
      text("1 s forecast drives quotes + cancels", c4 + 14, y1 + 40 + 66, { s: 12, c: "#fcd9a0" });
    }
    // ---- ensemble vs student
    a = show(4);
    if (a) {
      const yb = y3 + bh + 50, half = (W - 70) / 2 - 10, xs = c1 + half + 20;
      panelBox(c1, yb, half, 100, RD, "Ensemble (teacher): deep networks + trees", "36.6M weights → one blended forecast", a);
      const ex = c1 + 18, ey = yb + 64;
      for (let k = 0; k < 12; k++) { const x = ex + k * 22, pul = 0.5 + 0.5 * Math.sin(t * 3 - k * 0.5);
        ctx.globalAlpha = a; ctx.save(); ctx.shadowColor = RD; ctx.shadowBlur = 8 * pul; rrect(x, ey, 16, 16, 4, k < 4 ? "#b45309" : RD); ctx.restore(); }
      for (let k = 0; k < 6; k++) { ctx.globalAlpha = a * 0.8; ctx.fillStyle = GR; ctx.beginPath(); const x = ex + 12 * 22 + 8 + k * 14; ctx.moveTo(x, ey + 16); ctx.lineTo(x + 6, ey); ctx.lineTo(x + 12, ey + 16); ctx.fill(); }
      flow(a, ex + 12 * 22 + 6 * 14 + 22, ey + 8, c1 + half - 40, ey + 8, RD, 3);
      ctx.globalAlpha = a; ctx.save(); ctx.shadowColor = RD; ctx.shadowBlur = 16; ctx.fillStyle = RD; ctx.beginPath(); ctx.arc(c1 + half - 26, ey + 8, 9, 0, 7); ctx.fill(); ctx.restore();
      panelBox(xs, yb, half, 100, YE, "Student (distilled): one transformer", "same inputs · 9.0M weights · trained on the blend", a);
      ctx.globalAlpha = a; ctx.save(); ctx.shadowColor = YE; ctx.shadowBlur = 14 + 6 * Math.sin(t * 3); rrect(xs + 18, ey, 16, 16, 4, YE); ctx.restore();
      text("1 network instead of many: 0.7 ms faster", xs + 46, ey + 13, { s: 13, c: "#fde68a" });
      flow(a, c1 + half - 14, ey + 8, xs + 12, ey + 8, YE, 3);
      text("distil", c1 + half + 4, ey - 4, { s: 11, c: "#fde68a", a: "center" });
    }
    ctx.globalAlpha = 1;
  }

  // ------------------------------------------------------------------ final summary: every configuration
  function drawSummary(ctx, r) {
    const T = K.summary, W = r.width, x = 40; if (!T) return;
    text("All configurations: latest strategy (f30 exit gate)", x, 42, { w: 800, s: 21, c: "#fff" });
    text("1 ms runs: Nov 29 full day (91 markets), Nov 30 morning window (51). 5 ms test: full days (85 / 96). 2-day settled compounds the two days.", x, 66, { s: 13, c: COL.muted });
    const cols = [["Model", 0], ["Setup", 95], ["Nov 29 settled", 470], ["Nov 29 10 s / 1 s", 590], ["Nov 30 settled", 735], ["2-day settled", 855], ["2-day 10 s / 1 s", 975]];
    const y0 = 104;
    cols.forEach(([h, dx]) => text(h, x + dx, y0, { w: 700, s: 13, c: COL.ink }));
    const f = v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(1);
    T.forEach((row, k) => {
      const [model, cfg, s29, m10a, m1a, s30, s2, m10b, m1b] = row, y = y0 + 30 + k * 31, best = /^native 1 ms joins/.test(cfg) && model === "ensemble";
      if (best) rrect(x - 10, y - 20, W - 70, 29, 6, "#3b1d1f");
      if (k && model !== T[k - 1][0]) { ctx.strokeStyle = "#3a3d42"; ctx.beginPath(); ctx.moveTo(x - 10, y - 22); ctx.lineTo(W - 40, y - 22); ctx.stroke(); }
      const col = model === "ensemble" ? "#fca5a5" : "#c4b5fd";
      text(model, x, y, { s: 14, c: col, w: best ? 800 : 400 });
      text(cfg.replace(" (2.3 ms)", "").replace(" (1.6 ms)", ""), x + 95, y, { s: 14, c: best ? "#fff" : COL.ink, w: best ? 800 : 400 });
      [[s29, 470], [s30, 735], [s2, 855]].forEach(([v, dx]) => text(f(v) + "%", x + dx, y, { s: 15, c: "#fff", w: best ? 800 : 600 }));
      text(`${f(m10a)} / ${f(m1a)}`, x + 590, y, { s: 14, c: COL.ink2, w: best ? 800 : 400 });
      text(`${f(m10b)} / ${f(m1b)}`, x + 975, y, { s: 14, c: COL.ink2, w: best ? 800 : 400 });
    });
    const yb = y0 + 30 + T.length * 31 + 18;
    [["Native 1 ms ensemble is best", "joins and cancels every millisecond: best 2-day settled P&L and fill quality on the 1 ms data"],
     ["A separate cancel channel hurts", "on top of native 1 ms, with either model's cancels: the student's speed is not needed"],
     ["Ensemble beats student on fill quality", "in most like-for-like pairs (native 1 ms, 2 days: +7.7% vs +0.7% at 10 s); higher student settled figures are inventory luck"]].forEach(([h, b], k) => {
      text(h + ": ", x, yb + k * 26, { w: 800, s: 15, c: "#fff" }); ctx.font = FONT(800, 15); const wd = ctx.measureText(h + ": ").width;
      text(b, x + wd, yb + k * 26, { s: 15, c: COL.ink }); });
  }

  // ------------------------------------------------------------------ intro card (before the replay starts)
  function wrap(ctx, str, x, y, maxW, lh, opts) {
    ctx.font = FONT(opts.w || 400, opts.s || 15);
    const words = str.split(" "); let line = "", yy = y;
    for (const w of words) { const t = line ? line + " " + w : w; if (ctx.measureText(t).width > maxW && line) { text(line, x, yy, opts); line = w; yy += lh; } else line = t; }
    if (line) text(line, x, yy, opts);
    return yy + lh;
  }
  function drawIntro(ctx, r) {
    const W = r.width, H = r.height, x = 60, mw = W - 120;
    const cancelMode = !!K.cancelMode;
    text("What you are about to see", x, 56, { w: 800, s: 26, c: "#fff" });
    let y = 100;
    y = wrap(ctx, "Kalshi BTC 15-minute up/down contracts. The live strategy decides when to join the book and when to cancel, from a 1-second forecast of the YES price.", x, y, mw, 22, { s: 16, c: COL.ink2 }) + 12;
    const raw = GF ? GF.cfgs[1] : null, rows = [];
    if (GF) rows.push(["Step 1 · ensemble vs student, no 1 ms cancels", `Full days, same strategy: the live ensemble (12 deep networks + 6 tree models) vs the distilled student (one 9M-parameter transformer). On its own the student's fills are worse.`, raw.color]);
    rows.push(K.full1ms && K.full1ms.f30 ? ["Step 2 · 5 ms or 1 ms decisions, and do student cancels still help?", `Ensemble forecasts. Join on a 5 ms grid, or decide everything every 1 ms; with or without the student's faster 1 ms cancels.`, STU]
                     : [GF ? "Step 2 · add 1 ms cancels: whose forecast should cancel?" : "Base vs challenger", `The ensemble keeps joining. Cancels come from the ensemble (2.3 ms) or from the student, 0.7 ms faster (1.6 ms).`, STU]);
    rows.forEach(([h, b, c], ri) => {
      rrect(x, y - 4, 10, 52, 3, c); text(h, x + 24, y + 14, { w: 750, s: 17, c }); wrap(ctx, b, x + 24, y + 38, mw - 40, 21, { s: 15, c: COL.ink }); y += 82;
      if (ri === 0 && GF) {                       // Step 1 P&L: ensemble vs student, full days, no 1 ms cancels
        const [e, st] = GF.cfgs.map(cf => cf.key), d0 = K.days[0], fin = (src, k, d) => src[`${k}/${d}`].final;
        const both = (src, k) => K.days.reduce((acc, d) => acc + fin(src, k, d), 0);
        const comp = (src, k) => EQUITY * (K.days.reduce((acc, d) => acc * (1 + fin(src, k, d) / EQUITY), 1) - 1);
        text("Live 5 ms system, full days (Nov 29: 85 markets, Nov 30: 96)", x + 24, y, { s: 12, c: COL.muted });
        const cx = [x + 24, x + 330, x + 470, x + 640];
        y += 20; text(GF.cfgs[0].label, cx[1], y, { w: 700, s: 14, c: GF.cfgs[0].color }); text(GF.cfgs[1].label, cx[2], y, { w: 700, s: 14, c: GF.cfgs[1].color });
        const line = (lab, a_, b_, yy, strong) => { text(lab, cx[0], yy, { s: 14, c: strong ? "#fff" : COL.ink2, w: strong ? 650 : 400 });
          text(pct(a_), cx[1], yy, { w: 800, s: 15, c: "#fff" }); text(pct(b_), cx[2], yy, { w: 500, s: 15, c: COL.ink2 }); };
        const dn = d => d === "20261129" ? "Nov 29" : "Nov 30";
        let yy = y + 22;
        for (const d of K.days) { line(`Fill quality 10 s, ${dn(d)}`, fin(GF.closeout, e, d), fin(GF.closeout, st, d), yy); yy += 22; }
        line("Fill quality 10 s, both days (added)", both(GF.closeout, e), both(GF.closeout, st), yy, true); yy += 22;
        for (const d of K.days) { line(`Settled, ${dn(d)}`, fin(GF.regular, e, d), fin(GF.regular, st, d), yy); yy += 22; }
        line("Settled, both days (compounded)", comp(GF.regular, e), comp(GF.regular, st), yy, true); yy += 22;
        y = yy + 4;
      }
    });
    const F1 = K.full1ms;
    if (F1) {                       // Step 2 on the full Nov 29 at 1 ms (91 markets)
      text(F1.f30 ? "1 ms recordings (a different, finer data set): Nov 29 full day (91 markets); 2-day compounds with the Nov 30 morning (51)." : "Full Nov 29 at 1 ms (91 markets), ensemble joins in all three.", x + 24, y, { s: 12, c: COL.muted });
      const cx = [x + 24, x + 370, x + 530, x + 690];
      y += 22;
      const hdr = F1.f30 ? ["Fill quality, 1 s", "Fill quality, 10 s", "Settled Nov 29", "2-day compounded"] : ["Fill quality, 1 s", "Fill quality, 10 s", "Settled P&L"];
      if (F1.f30) cx.push(x + 850);
      hdr.forEach((h, k) => text(h, cx[k + 1], y, { w: 700, s: 13, c: COL.ink }));
      F1.rows.forEach(([lab, , m10, m1, st, rc, comp], k) => {
        const yy = y + 24 + k * 23, col = rc || (k === 0 ? COL.ink2 : (k === 1 ? ENS : STU)), best = F1.f30 && /^Native 1 ms joins/.test(lab);
        text(lab, cx[0], yy, { s: 14, c: col, w: best ? 800 : (k ? 650 : 400) });
        (comp == null ? [m1, m10, st] : [m1, m10, st, comp]).forEach((v, q) => text(pct(v), cx[q + 1], yy, { w: q === 3 || best ? 800 : 600, s: 15, c: "#fff" }));
      });
      y += 24 + F1.rows.length * 23 + 12;
      y = wrap(ctx, F1.f30 ? "On a 5 ms grid, the student's faster 1 ms cancels help a little. Deciding everything every 1 ms is much better, and then a separate student cancel channel only hurts: " +
        "the speed comes from the strategy, not from distillation. Accuracy wins here; on Nasdaq, where distillation bought 1,000× speed, speed won."
        : "1 ms cancels cut the immediate (1 s) pick-offs, and the faster student cuts the most. But over the full day the ensemble's fills are better: " +
        "the student's 0.7 ms does not make up for its weaker forecast. Accuracy wins here; on Nasdaq, where distillation bought 1,000× speed, speed won.", x, y, mw, 21, { w: 650, s: 15, c: "#fff" }) + 10;
    }
    if (!GF) wrap(ctx, "Then: one market slowly (forecasts, quotes, fills), speeding up, then both days, with skill P&L next to regular P&L, which is dominated by inventory luck.", x, y, mw, 21, { s: 14, c: COL.muted });
    if (!cancelMode) text("(replay below: ensemble vs student strategies until the cancel-configuration replay files arrive)", x, H - 24, { s: 12, c: COL.muted });
    else if (M) text(`Replay: Nov 29 ${M.open_et}-${M.close_et} ET market (slow, then faster) → Nov 29 and Nov 30 side by side → all configurations.`, x, H - 24, { s: 12, c: COL.muted });
  }

  // ------------------------------------------------------------------ run-through (both days): skill P&L above regular P&L
  function niceStep(span) { for (const s_ of [3, 6, 12, 30, 60, 120, 300]) if (span / s_ <= 6) return s_; return 600; }
  function drawRun(ctx, r, frac, panel, G) {
    const CF = G.cfgs, cfgOf = k => CF.find(c => c.key === k) || CF[0];
    const GD = G.days || K.days, W = r.width, H = r.height, days = S.showAll ? GD : GD.slice(0, 1), A = G.step2 ? G.keyA : CF[0].key, B = G.step2 ? G.keyB : CF[1].key, nd = days.length;
    const rows = (G.rows ? G.rows.map(([k_, src_, t_]) => [k_, G[src_], t_]) :
                  [["skill", G.closeout, "Skill P&L: every fill closed out 10 s later (no inventory luck)"],
                   ["regular", G.regular, G.full ? "Regular P&L: settled, carry after 840 s excluded" : "Regular P&L: settled, as the account sees it"]]).filter(x => x[1]);
    const pw = (W - 70 - nd * 40) / nd, rh = (H - 40 - rows.length * 40) / rows.length, totals = {};
    let live = null;
    rows.forEach(([kind, src, title], ri) => {
      let lo = 0, hi = 0; for (const d of days) for (const cf of CF) for (const p of (src[`${cf.key}/${d}`] || { pnl: [] }).pnl) { lo = Math.min(lo, p); hi = Math.max(hi, p); }
      const pad = (hi - lo) * 0.08 + 3; lo -= pad; hi += pad;
      const y0 = 40 + ri * (rh + 40), step = niceStep(hi - lo);
      text(title, 64, y0 - 16, { w: 700, s: 13, c: kind === "skill" ? "#fff" : COL.ink2 });
      days.forEach((day, k) => {
        const x0 = 64 + k * (pw + 40);
        const f = Math.max(0, Math.min(1, frac * nd - k));
        const e = src[`${A}/${day}`], s = src[`${B}/${day}`], axe = G.run[`${A}/${day}`] || e, axs = G.run[`${B}/${day}`] || s;
        const sers = CF.map(cf => [src[`${cf.key}/${day}`], cf]).filter(x => x[0]);
        const h0 = axe.h[0], h1 = Math.max(axe.h[axe.h.length - 1], axs.h[axs.h.length - 1], ...sers.map(([q]) => q.h[q.h.length - 1]));
        const tnow = f >= 1 ? h1 + 1e-3 : h0 + f * (h1 - h0);
        const X = t => x0 + pw * (Math.min(t, h1) - h0) / (h1 - h0), Y = v => y0 + rh * (1 - (v - lo) / (hi - lo));
        if (ri === 0) text(day === "20261129" ? "Sun Nov 29" : "Mon Nov 30", x0 + pw, y0 - 16, { w: 700, s: 13, c: COL.ink, a: "right" });
        for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) { ctx.strokeStyle = v === 0 ? COL.muted : GRIDC; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, Y(v)); ctx.lineTo(x0 + pw, Y(v)); ctx.stroke(); if (k === 0) text(v === 0 ? "0%" : pct(v).replace("+", ""), x0 - 6, Y(v) + 4, { s: 10, c: COL.muted, a: "right" }); }
        if (ri === rows.length - 1) for (let hh = Math.ceil(h0); hh <= h1; hh += 3) text(fmtT(hh), X(hh), y0 + rh + 14, { s: 10, c: COL.muted, a: "center" });
        for (const [ser, cf] of sers) {
          ctx.strokeStyle = cf.color; ctx.lineWidth = 2; ctx.setLineDash(cf.key === A ? [] : cf.dash); ctx.beginPath(); let st = false;
          for (let j = 0; j < ser.h.length && ser.h[j] <= tnow; j++) { const x = X(ser.h[j]), y = Y(ser.pnl[j]); st ? ctx.lineTo(x, y) : (ctx.moveTo(x, y), st = true); }
          ctx.stroke(); ctx.setLineDash([]);
        }
        if (f > 0 && f < 1) { ctx.strokeStyle = BTC; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(tnow), y0); ctx.lineTo(X(tnow), y0 + rh); ctx.stroke(); }
        totals[`${kind}/${day}`] = Object.fromEntries(sers.map(([q, cf]) => [cf.key, at(q.pnl, q.h, tnow)]));
        Object.assign(totals[`${kind}/${day}`], { a: totals[`${kind}/${day}`][A], b: totals[`${kind}/${day}`][B] });
        if (k === Math.min(nd - 1, Math.floor(frac * nd))) live = { t: tnow, day, mk: (axe.closes || []).filter(c => c[0] <= tnow).length };
      });
    });
    const row = (lab, key) => totals[key] ? `<span>${lab}</span>${CF.map(cf => `<b>${totals[key][cf.key] == null ? "—" : pct(totals[key][cf.key])}</b>`).join("")}` : "";
    let note = "";
    const dk = days[days.length - 1];
    if (frac >= 1 && totals[`skill/${dk}`] && totals[`regular/${dk}`]) {
      const flips = days.filter(d => Math.sign(totals[`skill/${d}`].a - totals[`skill/${d}`].b) !== Math.sign(totals[`regular/${d}`].a - totals[`regular/${d}`].b));
      const gap = d => [Math.abs(totals[`skill/${d}`].a - totals[`skill/${d}`].b), Math.abs(totals[`regular/${d}`].a - totals[`regular/${d}`].b)];
      const g30 = gap(dk), dn = dk === "20261129" ? "Nov 29" : "Nov 30";
      note = `<div class="iinfo" style="margin-top:8px"><b>Noise:</b> on ${dn} ${cfgOf(A).label} and ${cfgOf(B).label} are ${pct(g30[1]).replace("+", "")} apart on regular P&L and ${pct(g30[0]).replace("+", "")} on skill P&L` +
             `${flips.length ? `, and regular P&L ranks them the other way on ${flips.map(d => d === "20261129" ? "Nov 29" : "Nov 30").join(" and ")}` : ""}. Inventory held to settlement is a coin flip worth more than the difference in skill: judge on skill P&L and IC.</div>` +
             (G.step2 ? (G.keyA === "NAT" ? `<div class="iinfo" style="margin-top:6px"><b>Native 1 ms wins</b> on settled P&L and both fill measures. Adding the student's cancel channel on top only hurts: the student isn't needed.</div>`
                                          : `<div class="iinfo" style="margin-top:6px"><b>1 ms cancels cut immediate pick-offs</b> (1 s), the faster student most. Over 10 s and in settled P&L the ensemble's cancels are better: accuracy beats the student's 0.7 ms here.</div>`) : "") +
             (G.full ? `<div class="iinfo" style="margin-top:6px"><b>No 1 ms cancels yet.</b> On its own the distilled student's fills are worse than the ensemble's (skill P&L over both full days: ${pct(GD.reduce((q, d) => q + G.closeout[`${A}/${d}`].final, 0))} vs ${pct(GD.reduce((q, d) => q + G.closeout[`${B}/${d}`].final, 0))}). Next: 5 ms vs 1 ms decisions, and whether the student\'s faster cancels still help.</div>` : "") +
             (CF.some(c => c.key === "C") && K.full_days ? `<div class="iinfo" style="margin-top:6px"><b style="color:${cfgOf("C").color}">Raw student</b> is ahead in these windows: they are the overnight / morning hours where the student happens to do well. Over the full two days the ensemble's fills are better by ${(100 * (K.full_days.ens - K.full_days.stu) / EQUITY).toFixed(1)} pts, which is why the student is used for cancels, not joins.</div>` : "");
    }
    const hk = `${S.phase}|${frac >= 1}|${S.showAll}|${Math.round(frac * 400)}`;
    if (S.lastHtmlKey === hk) return;
    S.lastHtmlKey = hk;
    panel.querySelector("#kRead").innerHTML =
      `<div style="font-size:14px;font-weight:700;color:#fff;margin-bottom:4px">${G.full ? "Step 1 · full days, no 1 ms cancels" : (G.step2 ? (G.keyA === "NAT" ? "Step 2 · 5 ms vs native 1 ms" : "Step 2 · full Nov 29, 1 ms cancels") : "Step 2 · 1 ms windows, with 1 ms cancels")}</div>` +
      `<div style="font-size:13px;color:var(--muted)">${live ? `${live.day === "20261129" ? "Nov 29" : "Nov 30"} · ${fmtT(live.t)} ET · ${live.mk} markets settled` : ""}</div>` +
      (G.rows && CF.length > 4 ? `<div class="kgrid" style="margin-top:8px;grid-template-columns:1.6fr ${"1fr ".repeat(G.rows.length)}"><span></span>${G.rows.map(([k_]) => `<b>${({ m1: "1 s", skill: "10 s", regular: "settled" })[k_]}</b>`).join("")}` +
        CF.map(cf => `<span style="color:${cf.color};font-weight:${cf.key === G.keyA ? 800 : 400}">${cf.label}</span>` + G.rows.map(([k_]) => { const vs = days.map(d => (totals[`${k_}/${d}`] || {})[cf.key] || 0);
          const v = k_ === "regular" ? EQUITY * (vs.reduce((q, x) => q * (1 + x / EQUITY), 1) - 1) : vs.reduce((q, x) => q + x, 0); return `<b>${pct(v)}</b>`; }).join("")).join("") + `</div>` +
        `<div style="font-size:11px;color:var(--muted);margin-top:2px">${days.length > 1 ? "Nov 29 + Nov 30: markouts added, settled compounded (1 + a)(1 + b) − 1" : (days[0] === "20261129" ? "Nov 29" : "Nov 30")}</div>` + "<div style='display:none'>" : "") +
      `<div class="kgrid" style="margin-top:8px;grid-template-columns:1.1fr ${"1fr ".repeat(CF.length)}"><span></span>${CF.map(cf => `<b style="color:${cf.color}">${cf.label}</b>`).join("")}` +
      (G.rows ? GD.flatMap(d => G.rows.map(([k_]) => row(`${d === "20261129" ? "Nov 29" : "Nov 30"} ${({ m1: "1 s", skill: "10 s", regular: "settled" })[k_]}`, `${k_}/${d}`))).join("")
              : row("Nov 29 skill", "skill/20261129") + row("Nov 29 regular", "regular/20261129") + row("Nov 30 skill", "skill/20261130") + row("Nov 30 regular", "regular/20261130")) + `</div>` +
      (G.rows && CF.length > 4 ? "</div>" : "") +
      (GD.length < 2 ? "" : `<button class="ibtn" id="kAll" style="margin-top:8px;width:100%">${S.showAll ? "Show Nov 29 only" : (G.full ? "Include Nov 30" : "Include the Nov 30 window (weak morning)")}</button>`) +
      `<div style="font-size:11px;color:var(--muted);margin-top:4px">${G.windows ? G.windows + "." : ""}</div>` + note;
    const ab = panel.querySelector("#kAll"); if (ab) ab.onclick = () => { S.showAll = !S.showAll; S.lastHtmlKey = null; };
  }

  INTRO.register("K", {
    caption: K.cancelMode
      ? (GF ? `<b>Kalshi BTC 15-minute contracts:</b> first the ensemble vs its distilled student over full days, then 5 ms vs 1 ms decisions, and whether the student's faster cancels still help`
                                      : `<b>Kalshi BTC 15-minute contracts:</b> the live ensemble with its own 1 ms cancels (base) vs the same ensemble with the distilled student's cancels.`) +
        `<span class="small">${M ? `Market ${M.open_et}-${M.close_et} ET on Nov 29 slowly, then faster → Nov 29 and Nov 30 side by side → every configuration. Use Next ▸ to move on.` : ""}</span>`
      : `<b>Kalshi BTC 15-minute contracts, replayed:</b> the 18-model ensemble vs its distilled 9M-parameter student, same strategy.` +
        `<span class="small">${M ? "One market slowly, so you can see forecasts, quotes and fills; then faster; then both days." : "Both days of the latest strategy, market by market."}</span>`,
    init(panel) {
      S = { phase: "arch", showAll: true, mt: M ? M.t[0] : 0, run: 0, last: null, playing: true, win: 0 };
      const hk = location.hash.match(/kr=([0-9.]+)/), hm = location.hash.match(/km=([0-9.]+)/), hf = location.hash.match(/kf=([0-9.]+)/);   // test hooks
      if (hf && GF) { S.phase = "full"; S.run = +hf[1]; }
      if (/ki=1/.test(location.hash)) S.phase = "intro";
      if (/ks=1/.test(location.hash)) S.phase = "summary";
      if (hk) { S.phase = "run"; S.run = +hk[1]; }
      if (hm && M) { S.phase = "market"; S.mt = +hm[1]; S.mreal = +hm[1] - MSTART < 10 ? Math.max(0, +hm[1] - MSTART) : 22; }
      if (hk || hm || hf) setTimeout(() => { const g = panel.querySelector("#kGo"); if (g) g.style.display = "none"; }, 0);
      panel.innerHTML = `<style>.kgrid{display:grid;grid-template-columns:1.1fr 1fr 1fr;gap:3px 10px;font-size:14px}.kgrid span{color:var(--muted)}.kgrid b{font-variant-numeric:tabular-nums}</style>
        <div style="display:flex;gap:8px"><button class="ibtn" id="kPlay">Pause</button><button class="ibtn" id="kRestart">Restart</button><button class="ibtn" id="kSkip">${M ? "Skip to both days" : ""}</button></div>
        <button class="ibtn" id="kJump" style="margin-top:8px;width:100%">Skip to the market ▸</button>
        <button class="ibtn" id="kGo" style="margin-top:8px;width:100%;background:#3d8bfd;border-color:#3d8bfd;color:#fff;font-weight:700;font-size:17px;padding:12px">OK, start the replay ▶</button>
        <div id="kSpeed" style="font-size:24px;font-weight:800;color:#fff;margin:4px 0 0">1×</div>
        <div id="kRead"></div>
        <div class="iinfo" style="margin-top:8px">${GF ? "<b>Step 1</b><br>" + GF.cfgs.map(cf => `<span style="color:${cf.color}">━</span> ${cf.long}`).join("<br>") + "<br><b>Step 2</b><br>" : ""}${(K.fullday ? K.fullday.cfgs : CF).map(cf => `<span style="color:${cf.color}">━</span> ${cf.long || cf.label}`).join("<br>")}${M ? `<br><span style="color:#2fbf71">━</span> our bid <span style="color:#ef5350">━</span> our ask, one line style per setup · ▲▼ fills, green/red = 10 s markout` : ""}</div>`;
      panel.querySelector("#kPlay").onclick = e => { S.playing = !S.playing; S.last = null; e.target.textContent = S.playing ? "Pause" : "Play"; };
      panel.querySelector("#kRestart").onclick = () => { S.phase = "arch"; S.archT0 = null; S.mt = M ? MSTART : 0; S.run = 0; S.last = null; S.win = 0; go.style.display = ""; go.textContent = "Continue ▸"; };
      const go = panel.querySelector("#kGo");
      go.textContent = "Continue ▸";
      go.onclick = () => { if (S.phase === "arch") { S.phase = "intro"; go.textContent = "OK, start the replay ▶"; return; }
                           S.phase = M ? "market" : "run"; S.mreal = 0; S.mt = M ? MSTART : 0; S.win = 0; S.run = 0; S.last = null; go.style.display = "none"; };
      const jb = panel.querySelector("#kJump");
      jb.onclick = () => { if (!M) return; S.phase = "market"; S.mt = MSTART; S.mreal = 0; S.win = 0; S.run = 0; S.last = null; S.lastHtmlKey = null; go.style.display = "none"; };
      const sk = panel.querySelector("#kSkip");
      sk.textContent = "Next ▸";
      sk.onclick = () => { const nx = { arch: "intro", intro: M ? "market" : "run", full: M ? "market" : "run", market: "run", run: K.summary ? "summary" : "run", summary: "summary" }[S.phase]; if (nx === "market") { S.mt = MSTART; S.win = 0; S.mreal = 0; } S.phase = nx; S.run = 0; S.last = null; S.lastHtmlKey = null; if (nx === "intro") go.textContent = "OK, start the replay ▶"; else go.style.display = "none"; };
      this.panel = panel;
    },
    draw(r, tt, ctx, panel) {
      style(ctx);
      const dt = S.last == null ? 0 : Math.min(0.1, tt - S.last); S.last = tt;
      const sp = panel.querySelector("#kSpeed");
      const jbtn = panel.querySelector("#kJump"); if (jbtn) jbtn.style.display = (S.phase === "arch" || S.phase === "intro") && M ? "" : "none";
      if (S.phase === "summary") { sp.textContent = "summary"; panel.querySelector("#kRead").innerHTML = ""; drawSummary(ctx, r); return; }
      if (S.phase === "arch") { sp.textContent = "architecture"; panel.querySelector("#kRead").innerHTML = ""; drawArch(ctx, r, tt); return; }
      if (S.phase === "intro") { sp.textContent = "ready"; panel.querySelector("#kRead").innerHTML = ""; drawIntro(ctx, r); return; }
      if (S.phase === "market") {
        if (S.playing) { S.mreal = (S.mreal || 0) + dt; S.mt += dt * speedAt(); }
        if (S.mt >= M.end) { S.phase = "run"; S.run = 0; }
        else { const v_ = speedAt(); sp.textContent = `${v_ < 10 ? v_.toFixed(1).replace(".0", "") : Math.round(v_)}×`; drawMarket(ctx, r, S.mt, panel); return; }
      }
      if (S.phase === "full") {
        if (S.playing) S.run = Math.min(1, S.run + dt / RUN_SECONDS);
        const af = GF.run[`${GF.cfgs[0].key}/${K.days[0]}`], hf_ = (af.h.slice(-1)[0] - af.h[0]) * (S.showAll ? K.days.length : 1);
        sp.textContent = S.run >= 1 ? "Step 1 done · press Next ▸" : `${Math.round(hf_ * 3600 / RUN_SECONDS).toLocaleString()}×`;
        drawRun(ctx, r, S.run, panel, GF); return;
      }
      if (S.playing) S.run = Math.min(1, S.run + dt / RUN_SECONDS);
      const ax0 = GW.run[`${GW.step2 ? GW.keyA : CF[0].key}/${(GW.days || K.days)[0]}`];
      const hrs = (ax0.h.slice(-1)[0] - ax0.h[0]) * (S.showAll ? (GW.days || K.days).length : 1);
      sp.textContent = S.run >= 1 ? (K.summary ? "done · Next ▸ for the summary" : "done") : `${Math.round(hrs * 3600 / RUN_SECONDS).toLocaleString()}×`;
      drawRun(ctx, r, S.run, panel, GW);
    },
  });
})();
