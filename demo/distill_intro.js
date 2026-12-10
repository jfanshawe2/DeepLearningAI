// Interactive distillation scenes for demo/trading.html (acts A-D). Numbers come from demo/distill_data.js
// (built from the committed results by demo/build_distill_data.py). Exposes window.INTRO.start(key, canvas, panel) / stop().
(() => {
  const DD = window.DISTILL_DATA;
  const COL = { teacher: "#e5484d", student: "#eda100", mlp: "#2a78d6", good: "#2fbf71", bad: "#ef5350",
                ink: "#f1f0ec", ink2: "#b9b8b1", muted: "#7c7b76", grid: "#2a2c30", panel: "#1d2024", accent: "#3d8bfd" };
  const FONT = (w, s) => `${w} ${s}px -apple-system, "Helvetica Neue", Arial`;
  let raf = null, ctx = null, cv = null, panel = null, scene = null, t0 = 0, S = {};

  // seeded random, so drawings are stable between frames
  const rng = seed => () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;

  function size() {
    const r = cv.getBoundingClientRect(), d = devicePixelRatio || 1;
    if (cv.width !== Math.round(r.width * d) || cv.height !== Math.round(r.height * d)) { cv.width = r.width * d; cv.height = r.height * d; }
    ctx.setTransform(d, 0, 0, d, 0, 0);
    return r;
  }
  function text(s, x, y, o = {}) {
    ctx.font = FONT(o.w || 400, o.s || 13); ctx.fillStyle = o.c || COL.ink2; ctx.textAlign = o.a || "left";
    ctx.textBaseline = o.b || "alphabetic"; ctx.fillText(s, x, y); ctx.textBaseline = "alphabetic";
  }
  function rrect(x, y, w, h, r, fill, stroke) {
    ctx.beginPath(); ctx.roundRect(x, y, w, h, r);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke(); }
  }
  // a layered network: returns node positions; edges weighted by a seeded "weight" in [0, 1]
  function netLayout(x, y, w, h, layers, seed) {
    const R = rng(seed), nodes = layers.map((n, i) => Array.from({ length: n }, (_, j) => [x + w * i / (layers.length - 1), y + h * (j + 0.5) / n]));
    const edges = [];
    for (let i = 0; i < layers.length - 1; i++)
      for (const a of nodes[i]) for (const b of nodes[i + 1]) edges.push({ a, b, w: Math.pow(R(), 2.2), layer: i });
    return { nodes, edges, layers };
  }
  function drawNet(net, color, o = {}) {
    const keep = o.keep ?? 1, thr = keep >= 1 ? -1 : quantile(net.edges.map(e => e.w), 1 - keep);
    for (const e of net.edges) {
      if (e.w <= thr) continue;
      let a = 0.08 + 0.55 * e.w;
      if (o.quant) a = Math.round(a * 6) / 6;
      ctx.strokeStyle = color; ctx.globalAlpha = a * (o.alpha ?? 1); ctx.lineWidth = o.quant ? 0.6 + Math.round(e.w * 3) : 0.6 + 1.6 * e.w;
      ctx.beginPath(); ctx.moveTo(...e.a); ctx.lineTo(...e.b); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    const p = o.pulse;   // pulse position in layers (0 .. layers-1), or null
    net.nodes.forEach((col, i) => col.forEach(([x, y]) => {
      const lit = p != null && Math.abs(p - i) < 0.6;
      ctx.beginPath(); ctx.arc(x, y, o.r || 4, 0, 7);
      ctx.fillStyle = lit ? "#ffffff" : color; ctx.globalAlpha = lit ? 1 : 0.85; ctx.fill(); ctx.globalAlpha = 1;
      if (lit) { ctx.beginPath(); ctx.arc(x, y, (o.r || 4) + 5, 0, 7); ctx.strokeStyle = color; ctx.globalAlpha = 0.5; ctx.stroke(); ctx.globalAlpha = 1; }
    }));
  }
  const quantile = (a, q) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.max(0, Math.floor(q * s.length)))]; };
  function arrow(x1, y1, x2, y2, color, phase, o = {}) {   // animated dashed arrow
    ctx.strokeStyle = color; ctx.lineWidth = o.lw || 2.2; ctx.setLineDash([8, 6]); ctx.lineDashOffset = -phase * 40;
    ctx.beginPath(); ctx.moveTo(x1, y1);
    if (o.curve) ctx.quadraticCurveTo((x1 + x2) / 2, Math.min(y1, y2) - o.curve, x2, y2); else ctx.lineTo(x2, y2);
    ctx.stroke(); ctx.setLineDash([]);
    const ang = o.curve ? Math.atan2(y2 - (Math.min(y1, y2) - o.curve), x2 - (x1 + x2) / 2) : Math.atan2(y2 - y1, x2 - x1);
    ctx.fillStyle = color; ctx.beginPath(); ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - 11 * Math.cos(ang - 0.4), y2 - 11 * Math.sin(ang - 0.4)); ctx.lineTo(x2 - 11 * Math.cos(ang + 0.4), y2 - 11 * Math.sin(ang + 0.4)); ctx.fill();
  }
  function probBar(x, y, w, h, p, label, color) {
    rrect(x, y, w, h, 5, "#24272b");
    rrect(x, y, w * p, h, 5, color || COL.good);
    text(label, x, y - 6, { s: 12, c: COL.ink2 });
    text(`${Math.round(100 * p)}% up`, x + w + 8, y + h / 2 + 4, { w: 700, s: 14, c: COL.ink });
  }
  function book(x, y, w, h, tt, seed) {   // animated order book: 5 asks above, 5 bids below
    const R = rng(seed);
    const base = Array.from({ length: 10 }, () => 0.3 + 0.7 * R());
    const rowH = h / 11;
    text("Order book", x, y - 8, { w: 650, s: 13, c: COL.ink });
    for (let i = 0; i < 10; i++) {
      const isAsk = i < 5, lvl = isAsk ? 5 - i : i - 4;
      const v = Math.max(0.12, base[i] * (0.75 + 0.25 * Math.sin(tt * (1.3 + i * 0.37) + i)));
      const yy = y + rowH * (i + (isAsk ? 0 : 1));
      ctx.fillStyle = isAsk ? "#7d2f30" : "#1f5c3d"; ctx.fillRect(x + 54, yy + 2, (w - 60) * v, rowH - 4);
      text(`${isAsk ? "ask" : "bid"} ${lvl}`, x, yy + rowH / 2 + 4, { s: 11, c: isAsk ? "#ef9a9a" : "#81c995" });
    }
    text("— mid —", x + w / 2, y + rowH * 5.5 + 4, { s: 11, c: COL.muted, a: "center" });
  }

  // ======================================================================== scene A: teacher -> student
  const A = {
    caption: `<b>Distillation:</b> a big, slow <b style="color:#e5484d">teacher</b> trains a tiny, fast <b style="color:#eda100">student</b>.` +
             `<span class="small">Slow motion: 1 second on screen = 1 millisecond of market time. Press "New book update" and watch who answers before the price moves.</span>`,
    init() {
      S = { upd: -10, move: 0.8, p: 0.68, outcome: 1, late: 0, n: 0, auto: true, history: [] };
      panel.innerHTML = `<button class="ibtn" id="aNew">New book update</button>
        <label class="ichk"><input type="checkbox" id="aAuto" checked> auto every 4 s</label>
        <div class="iinfo" id="aInfo"></div>`;
      panel.querySelector("#aNew").onclick = () => A.update();
      panel.querySelector("#aAuto").onchange = e => { S.auto = e.target.checked; };
      A.update();
    },
    update() {
      const R = Math.random;
      S.upd = now();
      // time to the next move: 35% within 1 ms (empirical), heavy tail; drawn in ms
      S.move = R() < 0.35 ? 0.05 + 0.9 * R() : 1 + 6 * R() * R();
      S.p = 0.35 + 0.45 * R();
      S.outcome = R() < S.p ? 1 : 0;
      S.n++; if (S.move < DD.models.deeplob.latency_us / 1000) S.late++;
      S.seed = Math.floor(R() * 1e6);
    },
    draw(r, tt) {
      if (S.auto && tt - S.upd > 4.2) A.update();
      const e = tt - S.upd;                         // seconds on screen = ms of market time
      const W = r.width, H = r.height;
      book(24, 46, 180, H * 0.55, tt, S.seed || 1);
      // networks
      const tx = 270, tw = W * 0.42, th = H * 0.36;
      const teacher = netLayout(tx, 40, tw, th, [10, 14, 14, 14, 10, 6, 2], 7);
      const student = netLayout(tx + tw * 0.2, 60 + th + 40, tw * 0.55, th * 0.55, [6, 6, 4, 2], 11);
      const tLat = DD.models.deeplob.latency_us / 1000, sLat = DD.models.raw_conv.latency_us / 1000;   // ms
      const tp = Math.min(1, e / tLat), sp = Math.min(1, e / Math.max(sLat, 0.02));
      drawNet(teacher, COL.teacher, { pulse: tp < 1 ? tp * 6 : null, r: 4.5 });
      drawNet(student, COL.student, { pulse: sp < 1 ? sp * 3 : null, r: 4.5 });
      text(`Teacher: DeepLOB · ${DD.models.deeplob.params.toLocaleString()} weights · ${(tLat).toFixed(2)} ms`, tx, 30, { w: 650, s: 14, c: COL.teacher });
      text(`Student: Mini-DeepLOB · ${DD.models.raw_conv.params.toLocaleString()} weights · ${(sLat * 1000).toFixed(1)} µs`, tx + tw * 0.2, 50 + th + 40, { w: 650, s: 14, c: COL.student });
      // feed arrows from the book
      arrow(210, 46 + H * 0.27, tx - 8, 40 + th / 2, "#4a4d52", tt);
      arrow(210, 46 + H * 0.3, tx + tw * 0.2 - 8, 60 + th + 40 + th * 0.27, "#4a4d52", tt);
      // outputs
      const ox = tx + tw + 40, ow = Math.min(170, W - ox - 120);
      if (ow > 60) {
        if (sp >= 1) text("✓ answered", tx + tw * 0.75 + 16, 60 + th + 40 + th * 0.3, { w: 700, s: 15, c: COL.good });
        probBar(ox, 70, ow, 16, tp >= 1 ? S.p : 0, "Teacher's answer: P(price goes up)", COL.teacher);
        probBar(ox, 128, ow, 16, e > 1.2 ? S.outcome : 0, "What actually happened (one coin flip)", S.outcome ? COL.good : COL.bad);
        if (e > 1.2) text(S.outcome ? "UP" : "DOWN", ox + ow + 8, 158, { w: 750, s: 13, c: S.outcome ? COL.good : COL.bad });
        if (tp >= 1) probBar(ox, 186, ow, 16, 0.5 * S.outcome + 0.5 * S.p, "Student learns from 50% truth + 50% teacher", COL.student);
      }
      // timeline 0..3 ms
      const lx = 270, lw = W - lx - 40, ly = H - 54, X = ms => lx + lw * Math.min(ms, 3) / 3;
      ctx.strokeStyle = COL.grid; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(lx + lw, ly); ctx.stroke();
      for (let m = 0; m <= 3; m += 0.5) text(m + " ms", X(m), ly + 20, { s: 11, c: COL.muted, a: "center" });
      text("market time after the book update", lx, ly - 30, { s: 12, c: COL.muted });
      ctx.fillStyle = COL.accent; ctx.fillRect(X(Math.min(e, 3)) - 1, ly - 14, 2, 28);
      const mark = (ms, color, label, up) => { ctx.fillStyle = color; ctx.beginPath(); ctx.arc(X(ms), ly, 7, 0, 7); ctx.fill(); text(label, X(ms), up ? ly - 14 : ly + 36, { w: 650, s: 12, c: color, a: "center" }); };
      mark(sLat, COL.student, "student answers", true);
      if (e >= S.move) mark(S.move, COL.ink, "price moves!", false);
      if (e >= tLat) mark(tLat, COL.teacher, S.move < tLat ? "teacher: too late ✗" : "teacher answers ✓", true);
      panel.querySelector("#aInfo").innerHTML =
        `<b>Moves the teacher was too late for:</b> ${S.late} of ${S.n}<br><span style="color:var(--muted)">In real data 35% of moves come within 1 ms, before DeepLOB (1.76 ms) can answer. The student answers in 1.5 µs.</span>` +
        `<br><br><b>Accuracy</b><br>DeepLOB (teacher) ${(100 * DD.models.deeplob.acc).toFixed(1)}%<br>Mini-DeepLOB trained alone ${(100 * DD.models.raw_conv.acc_alone).toFixed(1)}%<br>` +
        `Mini-DeepLOB distilled <b style="color:#eda100">${(100 * DD.models.raw_conv.acc_kd).toFixed(1)}%</b>, with extra teacher-labelled data <b style="color:#eda100">${(100 * DD.models.raw_conv.acc_extra).toFixed(1)}%</b>`;
    },
  };

  // ======================================================================== scene B: why soft labels help
  const B = {
    caption: `<b>Why does copying the teacher help?</b> A price move is mostly luck: the same-looking moment goes up 65% of the time.` +
             `<span class="small">The outcome is a coin flip (0 or 1). The teacher gives the odds (0.65). Learning the odds from coin flips takes many more examples.</span>`,
    init() {
      S = { flips: [], start: now(), nIdx: 2 };
      panel.innerHTML = `<button class="ibtn" id="bReset">Flip again</button>
        <label class="islider">Training examples <input type="range" id="bN" min="0" max="${DD.toy.sizes.length - 1}" value="2"><span id="bNv"></span></label>
        <div class="iinfo" id="bInfo"></div>`;
      panel.querySelector("#bReset").onclick = () => { S.flips = []; S.start = now(); };
      panel.querySelector("#bN").oninput = e => { S.nIdx = +e.target.value; };
    },
    draw(r, tt) {
      const W = r.width, H = r.height, P = 0.65;
      const want = Math.min(100, Math.floor((tt - S.start) * 14));
      while (S.flips.length < want) S.flips.push(Math.random() < P ? 1 : 0);
      // grid of 100 identical moments
      const gx = 30, gy = 50, cell = Math.min(30, (W * 0.42) / 10, (H - 230) / 10);
      text("100 moments that look identical (true odds: 65% up)", gx, gy - 14, { w: 650, s: 13, c: COL.ink });
      for (let i = 0; i < 100; i++) {
        const x = gx + (i % 10) * cell, y = gy + Math.floor(i / 10) * cell, f = S.flips[i];
        rrect(x + 2, y + 2, cell - 4, cell - 4, 4, f === undefined ? "#24272b" : f ? "#1f7a4a" : "#8b2e2c");
        if (f !== undefined) text(f ? "↑" : "↓", x + cell / 2, y + cell / 2 + 5, { w: 700, s: 14, c: "#fff", a: "center" });
      }
      // running estimate from outcomes vs teacher
      const ex = gx, ey = gy + cell * 10 + 34, ew = cell * 10, eh = H - ey - 30;
      text("What a student would learn after n moments", ex, ey - 10, { w: 650, s: 13, c: COL.ink });
      const Y = p => ey + eh * (1 - p);
      ctx.strokeStyle = COL.grid; for (const p of [0, 0.5, 1]) { ctx.beginPath(); ctx.moveTo(ex, Y(p)); ctx.lineTo(ex + ew, Y(p)); ctx.stroke(); text(p.toFixed(1), ex - 6, Y(p) + 4, { s: 11, c: COL.muted, a: "right" }); }
      ctx.strokeStyle = COL.ink2; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(ex, Y(P)); ctx.lineTo(ex + ew, Y(P)); ctx.stroke(); ctx.setLineDash([]);
      ctx.strokeStyle = COL.ink; ctx.lineWidth = 2; ctx.beginPath(); let s = 0;
      S.flips.forEach((f, i) => { s += f; const x = ex + ew * (i + 1) / 100; i ? ctx.lineTo(x, Y(s / (i + 1))) : ctx.moveTo(x, Y(s / (i + 1))); }); ctx.stroke();
      ctx.strokeStyle = COL.student; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(ex, Y(0.66)); ctx.lineTo(ex + ew * S.flips.length / 100, Y(0.655)); ctx.stroke();
      const yc = Y(S.flips.length ? s / S.flips.length : 0.5), yt = Y(0.655);
      text("from coin flips", ex + ew + 8, yc + (yc >= yt ? Math.max(4, 16 - (yc - yt)) : -4), { w: 650, s: 12, c: COL.ink });
      text("from the teacher", ex + ew + 8, yt + (yc >= yt ? -6 : 14), { w: 650, s: 12, c: COL.student });
      // right: toy experiment (accuracy vs n)
      const T = DD.toy, sizes = T.sizes, rx = W * 0.56, rw = W - rx - 30, ry = 50, rh = H * 0.5;
      text("Toy experiment: small network, 30 repeats", rx, ry - 14, { w: 650, s: 13, c: COL.ink });
      const lo = 0.56, hi = 0.68, XX = i => rx + rw * i / (sizes.length - 1), YY = a => ry + rh * (1 - (a - lo) / (hi - lo));
      for (let a = 0.56; a <= 0.68 + 1e-9; a += 0.02) { ctx.strokeStyle = COL.grid; ctx.beginPath(); ctx.moveTo(rx, YY(a)); ctx.lineTo(rx + rw, YY(a)); ctx.stroke(); text((100 * a).toFixed(0) + "%", rx - 6, YY(a) + 4, { s: 11, c: COL.muted, a: "right" }); }
      sizes.forEach((n, i) => text(n >= 1000 ? n / 1000 + "k" : n, XX(i), ry + rh + 18, { s: 11, c: COL.muted, a: "center" }));
      text("training examples", rx + rw / 2, ry + rh + 36, { s: 11, c: COL.muted, a: "center" });
      ctx.strokeStyle = COL.ink2; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(rx, YY(T.bayes_acc)); ctx.lineTo(rx + rw, YY(T.bayes_acc)); ctx.stroke(); ctx.setLineDash([]);
      text("best possible", rx + 6, YY(T.bayes_acc) - 6, { s: 11, c: COL.muted });
      const line = (key, color, lab) => {
        ctx.strokeStyle = color; ctx.lineWidth = 2.6; ctx.beginPath();
        sizes.forEach((n, i) => { const v = T.acc[key][String(n)][0]; i ? ctx.lineTo(XX(i), YY(v)) : ctx.moveTo(XX(i), YY(v)); }); ctx.stroke();
        sizes.forEach((n, i) => { ctx.fillStyle = color; ctx.beginPath(); ctx.arc(XX(i), YY(T.acc[key][String(n)][0]), i === S.nIdx ? 7 : 3.5, 0, 7); ctx.fill(); });
        text(lab, XX(sizes.length - 1) - 4, YY(T.acc[key][String(sizes[sizes.length - 1])][0]) + (key === "0/1 labels" ? 18 : -10), { w: 650, s: 12, c: color, a: "right" });
      };
      line("0/1 labels", COL.ink2, "learning from outcomes (0/1)");
      line("perfect teacher", COL.student, "learning from the teacher's odds");
      ctx.strokeStyle = COL.accent; ctx.beginPath(); ctx.moveTo(XX(S.nIdx), ry); ctx.lineTo(XX(S.nIdx), ry + rh); ctx.stroke();
      const n = sizes[S.nIdx], a0 = T.acc["0/1 labels"][String(n)][0], a1 = T.acc["perfect teacher"][String(n)][0];
      panel.querySelector("#bNv").textContent = n.toLocaleString();
      // binary vs 3-class summary
      const tc = DD.three_class.raw_conv, tm = DD.three_class.mlp;
      const g = (o, k) => (100 * (o[k] - o.direct)).toFixed(2);
      panel.querySelector("#bInfo").innerHTML =
        `<b>With ${n.toLocaleString()} examples</b><br>from outcomes: ${(100 * a0).toFixed(1)}%<br>from the teacher: <b style="color:#eda100">${(100 * a1).toFixed(1)}%</b>` +
        `<br><br><b>Not "dark knowledge"</b><br><span style="color:var(--muted)">Hinton's explanation is that the teacher says how alike the wrong answers are. With up/down there is only one wrong answer. Adding a third class (flat) should help distillation more, yet it helps <i>less</i>:</span><br>` +
        `Feature MLP: +${g(tm.binary, "kd_tau1")} pts (up/down) vs +${g(tm["3class"], "kd_tau1")} (3 classes)<br>Mini-DeepLOB: +${g(tc.binary, "kd_tau1")} vs +${g(tc["3class"], "kd_tau1")}<br>` +
        `<span style="color:var(--muted)">So distillation here works by <b style="color:#f1f0ec">removing label noise</b>.</span>`;
    },
  };

  // ======================================================================== scene C: the methods
  const C = {
    caption: `<b>Eight ways to distil</b>, all tested on the same data with 3 seeds. Click a method to see how it works and what it gave.` +
             `<span class="small">Bars: accuracy change in points (test day); dots: untouched days. Selection on the validation day only.</span>`,
    init() {
      S = { sel: +((location.hash.match(/m=(\d)/) || [0, 0])[1]), tau: 1 };
      panel.innerHTML = `<div class="ilist" id="cList">${DD.methods.map((m, i) => `<button class="imeth" data-i="${i}"><span>${m.name}</span><em class="v-${m.verdict.replace(/[^a-z]/g, "")}">${m.verdict}</em></button>`).join("")}</div>
        <label class="islider" id="cTau" style="display:none">Temperature τ <input type="range" id="cTauR" min="1" max="8" step="0.5" value="1"><span id="cTauV">1</span></label>
        <div class="iinfo" id="cInfo"></div>`;
      panel.querySelectorAll(".imeth").forEach(b => b.onclick = () => { S.sel = +b.dataset.i; });
      panel.querySelector("#cTauR").oninput = e => { S.tau = +e.target.value; panel.querySelector("#cTauV").textContent = S.tau; };
    },
    draw(r, tt) {
      const m = DD.methods[S.sel], W = r.width, H = r.height;
      panel.querySelectorAll(".imeth").forEach(b => b.classList.toggle("on", +b.dataset.i === S.sel));
      panel.querySelector("#cTau").style.display = m.key === "temp" ? "" : "none";
      // layout: data (left), teacher (top middle), student (bottom middle), result bars (bottom)
      const dx = 30, dy = 70, dw = 130, dh = 120;
      const tx = W * 0.3, ty = 40, tw = W * 0.3, th = 130;
      const sx = W * 0.62, sy = 210, sw = W * 0.2, sh = 90;
      // data stack
      for (let i = 0; i < 5; i++) rrect(dx + i * 4, dy + i * 6, dw, dh - 30, 6, "#24272b", "#3a3d42");
      text("Training data", dx, dy - 12, { w: 650, s: 13, c: COL.ink });
      text("book updates", dx + 14, dy + 40, { s: 12, c: COL.muted }); text("+ true 0/1 labels", dx + 14, dy + 58, { s: 12, c: COL.muted });
      if (m.key === "extra") {
        for (let i = 0; i < 4; i++) rrect(dx + i * 4, dy + 150 + i * 6, dw, 60, 6, "#2a2416", "#6b5420");
        text("+1.8M extra updates", dx + 10, dy + 182, { w: 650, s: 12, c: COL.student }); text("no labels", dx + 10, dy + 198, { s: 11, c: COL.muted });
        arrow(dx + dw + 14, dy + 185, tx - 10, ty + th * 0.75, COL.student, tt);
        arrow(dx + dw + 14, dy + 195, sx - 10, sy + sh * 0.6, COL.student, tt, { curve: -40 });
      }
      // teacher block
      const isTree = m.key === "tree", isBorn = m.key === "born";
      rrect(tx, ty, tw, th, 12, "#2a1718", COL.teacher);
      const tnet = netLayout(tx + 20, ty + 26, tw - 40, th - 40, [8, 10, 10, 8, 2], 3);
      if (isBorn) {
        const snet0 = netLayout(tx + tw * 0.3, ty + 30, tw * 0.4, th - 50, [5, 5, 3, 2], 21);
        drawNet(snet0, COL.student, { r: 3.5 });
        text("Teacher = a trained student (generation 1)", tx + 12, ty + 18, { w: 650, s: 13, c: COL.student });
      } else {
        drawNet(tnet, COL.teacher, { r: 3.2, pulse: (tt * 1.5) % 5 });
        text(m.key === "latency" ? "Teacher trained on the move 1 ms later" : "Teacher (DeepLOB / LightGBM)", tx + 12, ty + 18, { w: 650, s: 13, c: COL.teacher });
      }
      // student block
      rrect(sx, sy, sw, sh, 12, "#2a2416", COL.student);
      if (isTree) {   // a little tree
        const cx = sx + sw / 2, lv = [[cx, sy + 22]], kids = [];
        ctx.strokeStyle = COL.student; ctx.lineWidth = 2;
        for (const [x, y] of lv) for (const d of [-1, 1]) { const k = [x + d * sw * 0.22, y + 26]; kids.push(k); ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(...k); ctx.stroke(); }
        for (const [x, y] of kids) for (const d of [-1, 1]) { ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + d * sw * 0.1, y + 26); ctx.stroke(); ctx.fillStyle = COL.student; ctx.fillRect(x + d * sw * 0.1 - 4, y + 24, 8, 8); }
        ctx.fillStyle = COL.student; ctx.beginPath(); ctx.arc(cx, sy + 22, 5, 0, 7); ctx.fill();
        text("Student: small trees", sx, sy - 8, { w: 650, s: 13, c: COL.student });
      } else {
        const snet = netLayout(sx + 16, sy + 16, sw - 32, sh - 28, [5, 5, 3, 2], 5);
        drawNet(snet, COL.student, { r: 3.2, pulse: (tt * 3) % 4 });
        text(isBorn ? "Student (generation 2, same size)" : "Student (tiny, fast)", sx, sy - 8, { w: 650, s: 13, c: COL.student });
      }
      // arrows
      arrow(dx + dw + 14, dy + 40, tx - 10, ty + th * 0.45, "#4a4d52", tt);
      arrow(dx + dw + 14, dy + 60, sx - 10, sy + sh * 0.35, "#4a4d52", tt, { curve: -10 });
      text("true label (0/1)", (dx + dw + sx) / 2 - 20, sy + 14, { s: 12, c: COL.muted, a: "center" });
      const carrier = m.key === "logit" ? "raw score (logit) 0.75" : m.key === "fitnets" ? "" : m.key === "temp" ? "softened probabilities" : "probabilities (0.68 up)";
      arrow(tx + tw - 20, ty + th + 4, sx + sw * 0.4, sy - 22, COL.teacher, tt);
      if (carrier) text(carrier, tx + tw + 14, ty + th - 24, { w: 650, s: 13, c: COL.teacher });
      if (m.key === "fitnets") {   // hidden-layer hint
        const hx = tx + tw * 0.55, hy = ty + th * 0.5;
        ctx.strokeStyle = "#c58af9"; ctx.lineWidth = 2; ctx.strokeRect(hx - 18, ty + 26, 36, th - 40);
        text("hidden state (64)", hx, ty + th + 18, { s: 12, c: "#c58af9", a: "center" });
        rrect(sx + sw * 0.25 - 50, sy + sh + 40, 100, 28, 6, "#2a1f36", "#c58af9");
        text("projection", sx + sw * 0.25, sy + sh + 59, { s: 12, c: "#c58af9", a: "center" });
        arrow(hx, ty + th, sx + sw * 0.25 - 50, sy + sh + 54, "#c58af9", tt, { curve: -60 });
        arrow(sx + sw * 0.25, sy + sh + 40, sx + sw * 0.4, sy + sh - 4, "#c58af9", tt);
        text("probabilities", tx + tw + 14, ty + th - 24, { w: 650, s: 13, c: COL.teacher });
      }
      if (m.key === "temp") {   // 2-class vs 3-class softmax at temperature tau
        const bx = tx, by = sy + sh + 70, soft = (z, tau) => { const e = z.map(v => Math.exp(v / tau)), s = e.reduce((a, b) => a + b); return e.map(v => v / s); };
        const p2 = soft([0, 0.75], S.tau), p3 = soft([-0.6, 0.1, 0.9], S.tau);
        text(`Up / down at τ = ${S.tau}`, bx, by - 8, { w: 650, s: 13, c: COL.ink });
        ["down", "up"].forEach((l, i) => { rrect(bx + i * 70, by + 90 * (1 - p2[i]), 50, 90 * p2[i], 4, i ? COL.good : COL.bad); text(l, bx + 25 + i * 70, by + 106, { s: 12, a: "center" }); });
        text(`Down / flat / up at τ = ${S.tau}`, bx + 200, by - 8, { w: 650, s: 13, c: COL.ink });
        ["down", "flat", "up"].forEach((l, i) => { rrect(bx + 200 + i * 70, by + 90 * (1 - p3[i]), 50, 90 * p3[i], 4, [COL.bad, COL.muted, COL.good][i]); text(l, bx + 225 + i * 70, by + 106, { s: 12, a: "center" }); });
      }
      // result bars
      const gx = 30, gy = H - 64, gw = Math.min(560, W * 0.45);
      {
        const items = Object.entries(m.gains), mx = 0.55;   // same scale for every method: standard distillation is about +0.5
        text(`Result (${m.vs}), points`, gx, gy - 28 - 22 * (items.length - 1), { w: 650, s: 13, c: COL.ink });
        items.forEach(([k, v], i) => {
          const y = gy - 22 * (items.length - 1 - i) - 14, X0 = gx + 110 + gw / 2, sc = (gw / 2) / mx;
          text({ mlp: "Feature MLP", raw_conv: "Mini-DeepLOB", tree: "15-leaf trees" }[k], gx, y + 12, { s: 12 });
          ctx.strokeStyle = COL.grid; ctx.beginPath(); ctx.moveTo(X0, y - 4); ctx.lineTo(X0, y + 18); ctx.stroke();
          ctx.fillStyle = k === "mlp" ? COL.mlp : COL.student; ctx.fillRect(Math.min(X0, X0 + v.test * sc), y, Math.max(2, Math.abs(v.test * sc)), 14);
          if (v.oos != null) { ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(X0 + v.oos * sc, y + 7, 4, 0, 7); ctx.fill(); }
          text(`${v.test >= 0 ? "+" : ""}${v.test.toFixed(2)}`, X0 + Math.max(0, v.test * sc, (v.oos || 0) * sc) + 12, y + 12, { w: 700, s: 12, c: COL.ink });
        });
      }
      panel.querySelector("#cInfo").innerHTML = `<b>${m.name}</b><br>${m.text}`;
    },
  };

  // ======================================================================== scene D: compression
  const D = {
    caption: `<b>Then make the student smaller and faster:</b> prune the weights that don't matter, store the rest in 8 bits.` +
             `<span class="small">Drag the slider: the smallest weights disappear first (lottery-ticket pruning, retrained after each cut).</span>`,
    init() {
      S = { keep: 1, quant: false, kill: null };
      panel.innerHTML = `<label class="islider">Weights kept <input type="range" id="dKeep" min="0" max="100" value="100"><span id="dKeepV">100%</span></label>
        <label class="ichk"><input type="checkbox" id="dQ"> store weights in 8 bits (int8)</label>
        <button class="ibtn" id="dTop">Remove the 100 most important weights</button>
        <button class="ibtn" id="dRand">Remove 100 random weights</button>
        <div class="iinfo" id="dInfo"></div>`;
      const k = panel.querySelector("#dKeep");
      k.oninput = () => { const pct = 100 - +k.value * 0.95; S.keep = pct / 100; panel.querySelector("#dKeepV").textContent = pct.toFixed(0) + "%"; };
      panel.querySelector("#dQ").onchange = e => { S.quant = e.target.checked; };
      panel.querySelector("#dTop").onclick = () => { S.kill = S.kill === "top" ? null : "top"; };
      panel.querySelector("#dRand").onclick = () => { S.kill = S.kill === "rand" ? null : "rand"; };
    },
    draw(r, tt) {
      const W = r.width, H = r.height;
      const net = netLayout(60, 60, W * 0.55, H - 140, [14, 10, 10, 12, 8, 2], 17);
      if (S.kill) {   // hide the strongest (or random) 100 of the drawn edges as a visual
        const order = S.kill === "top" ? [...net.edges].sort((a, b) => b.w - a.w) : [...net.edges].sort((a, b) => (a.w * 1e4 % 1) - (b.w * 1e4 % 1));
        order.slice(0, 40).forEach(e => { e.dead = true; });
        net.edges = net.edges.filter(e => !e.dead);
      }
      drawNet(net, COL.student, { keep: S.keep, quant: S.quant, r: 4.5, pulse: (tt * 2.5) % 6 });
      text(`Mini-DeepLOB: ${Math.round(DD.models.raw_conv.params * S.keep).toLocaleString()} of ${DD.models.raw_conv.params.toLocaleString()} weights`, 60, 36, { w: 650, s: 15, c: COL.student });
      // accuracy curve with the cursor
      const cx = W * 0.66, cw = W - cx - 30, cy = 60, ch = H * 0.45;
      const lo = 0.650, hi = 0.668, X = k => cx + cw * (Math.log(1 / k) / Math.log(1 / 0.05)), Y = a => cy + ch * (1 - (a - lo) / (hi - lo));
      text("Test accuracy vs weights kept", cx, cy - 14, { w: 650, s: 13, c: COL.ink });
      for (const a of [0.652, 0.656, 0.660, 0.664]) { ctx.strokeStyle = COL.grid; ctx.beginPath(); ctx.moveTo(cx, Y(a)); ctx.lineTo(cx + cw, Y(a)); ctx.stroke(); text((100 * a).toFixed(1) + "%", cx - 6, Y(a) + 4, { s: 11, c: COL.muted, a: "right" }); }
      for (const k of [1, 0.5, 0.2, 0.1, 0.05]) text(Math.round(k * 100) + "%", X(k), cy + ch + 18, { s: 11, c: COL.muted, a: "center" });
      const curve = (pts, color, lab) => {
        ctx.strokeStyle = color; ctx.lineWidth = 2.4; ctx.beginPath();
        [[1, DD.prune.dense], ...pts].forEach(([k, a], i) => i ? ctx.lineTo(X(k), Y(a)) : ctx.moveTo(X(k), Y(a))); ctx.stroke();
        text(lab, X(pts[pts.length - 1][0]), Y(pts[pts.length - 1][1]) + 16, { w: 650, s: 11, c: color, a: "right" });
      };
      curve(DD.prune.ticket, COL.student, "lottery ticket");
      curve(DD.prune.fresh, COL.muted, "same mask, fresh init");
      ctx.strokeStyle = COL.accent; ctx.beginPath(); ctx.moveTo(X(Math.max(S.keep, 0.05)), cy); ctx.lineTo(X(Math.max(S.keep, 0.05)), cy + ch); ctx.stroke();
      const interp = (pts, k) => { const all = [[1, DD.prune.dense], ...pts]; for (let i = 1; i < all.length; i++) if (k >= all[i][0]) { const [k0, a0] = all[i - 1], [k1, a1] = all[i]; return a1 + (a0 - a1) * (k - k1) / (k0 - k1); } return all[all.length - 1][1]; };
      const acc = interp(DD.prune.ticket, S.keep);
      const qn = DD.quant, latNs = S.quant ? (S.keep <= 0.7 ? qn.pruned_int8_ns : qn.int8_ns) : qn.float_ns;
      const sw = DD.super_weights, swc = sw.curve["100"];
      panel.querySelector("#dInfo").innerHTML =
        `<b>Accuracy</b> ${(100 * acc).toFixed(2)}% <span style="color:var(--muted)">(full model ${(100 * DD.prune.dense).toFixed(2)}%)</span><br>` +
        `<b>Latency in C</b> <b style="color:#eda100">${(latNs / 1000).toFixed(2)} µs</b> <span style="color:var(--muted)">(float ${(qn.float_ns / 1000).toFixed(2)} → int8 ${(qn.int8_ns / 1000).toFixed(2)} → pruned + int8 ${(qn.pruned_int8_ns / 1000).toFixed(2)})</span><br><br>` +
        `<span style="color:var(--muted)">Only 17–21% of the weights are needed. Int8 costs ≤ 0.07 pts once the first layer's input is clipped.</span><br><br>` +
        (S.kill ? `<b>${S.kill === "top" ? "Top 100 weights removed" : "100 random weights removed"}</b>: validation accuracy ${(100 * sw.base).toFixed(1)}% → <b style="color:${S.kill === "top" ? "#ef5350" : "#2fbf71"}">${(100 * (S.kill === "top" ? swc.top_acc : swc.rand_acc)).toFixed(1)}%</b>` +
         (S.kill === "top" ? `<br><span style="color:var(--muted)">The biggest ones read 10 ms order flow and level-1 queue imbalance.</span>` : "") : "");
    },
  };


  // ======================================================================== scene E: a bigger model
  const E = {
    caption: `<b>Does it hold for a bigger model?</b> The same ideas on an ensemble of 9M-weight transformers, forecasting a short-horizon binary prediction market (a separate project).` +
             `<span class="small">Signal = correlation of the forecast with the realised move (IC) on a held-out day. Toggle the market on the right to see when speed is worth more than accuracy.</span>`,
    init() {
      S = { market: location.hash.includes("m=nas") ? "nas" : "pm", tilt: 0 };
      const B = DD.big;
      panel.innerHTML = `<div class="ilist">
          <button class="imeth" id="eNas"><span>Nasdaq order book (this project)</span></button>
          <button class="imeth" id="ePm"><span>Prediction market, 9M transformer</span></button></div>
        <div class="iinfo" id="eWhy"></div>
        <div class="iinfo"><b>Same lessons at 9M weights</b><br>
          • Mask all ${B.pruning.heads_masked} attention heads, or cut the feed-forward layers to ${100 * B.pruning.ffn_keep}%: signal unchanged.<br>
          • int8: no accuracy loss, but ${(B.int8.cpu_int8_ms / B.int8.cpu_fp32_ms).toFixed(1)}× <i>slower</i> on a CPU (${B.int8.cpu_fp32_ms} → ${B.int8.cpu_int8_ms} ms).<br>
          • Fine-tuning to recent days hurt: none ${B.adapt_ic_1s.none.toFixed(3)} › head only ${B.adapt_ic_1s.head.toFixed(3)} › LoRA ${B.adapt_ic_1s.lora.toFixed(3)} › full ${B.adapt_ic_1s.full.toFixed(3)}.<br>
          <span style="color:var(--muted)">Student target = a·teacher + (1−a)·real label, a = ${B.alpha[0]} at 1 s → ${B.alpha[4]} at 60 s. No clean labels-only ablation exists.</span></div>`;
      panel.querySelector("#eNas").onclick = () => { S.market = "nas"; };
      panel.querySelector("#ePm").onclick = () => { S.market = "pm"; };
    },
    draw(r, tt) {
      const B = DD.big, W = r.width, H = r.height;
      panel.querySelector("#eNas").classList.toggle("on", S.market === "nas");
      panel.querySelector("#ePm").classList.toggle("on", S.market === "pm");
      // ---- ensemble -> student (left)
      const lx = 30, ly = 46, bw = 54, bh = 34, gap = 10;
      text(`Teacher: ${B.n_deep} transformers (${(B.member_params / 1e6).toFixed(1)}M weights each) + ${B.n_tree} tree models`, lx, ly - 14, { w: 650, s: 13, c: COL.teacher });
      const cells = [];
      for (let i = 0; i < B.n_deep; i++) {
        const x = lx + (i % 4) * (bw + gap), y = ly + Math.floor(i / 4) * (bh + gap);
        rrect(x, y, bw, bh, 6, "#2a1718", COL.teacher);
        for (let k = 0; k < 4; k++) { ctx.strokeStyle = COL.teacher; ctx.globalAlpha = 0.5 + 0.5 * Math.sin(tt * 3 + i + k); ctx.beginPath(); ctx.moveTo(x + 8 + k * 11, y + 8); ctx.lineTo(x + 12 + k * 11, y + bh - 8); ctx.stroke(); }
        ctx.globalAlpha = 1; cells.push([x + bw, y + bh / 2]);
      }
      const ty = ly + 3 * (bh + gap) + 6;
      for (let i = 0; i < B.n_tree; i++) {
        const cx = lx + 18 + i * 40, cy = ty + 6;
        ctx.strokeStyle = "#3a9e6e"; ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx - 9, cy + 12); ctx.moveTo(cx, cy); ctx.lineTo(cx + 9, cy + 12); ctx.stroke();
        ctx.fillStyle = "#3a9e6e"; [[cx, cy], [cx - 9, cy + 12], [cx + 9, cy + 12]].forEach(([a, b]) => { ctx.beginPath(); ctx.arc(a, b, 3, 0, 7); ctx.fill(); });
        cells.push([cx + 10, cy + 8]);
      }
      const ax = lx + 4 * (bw + gap) + 50, ay = ly + 70;
      for (const [x, y] of cells) { ctx.strokeStyle = "#4a4d52"; ctx.lineWidth = 1; ctx.setLineDash([4, 5]); ctx.lineDashOffset = -tt * 30; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(ax - 16, ay); ctx.stroke(); }
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(ax, ay, 16, 0, 7); ctx.fillStyle = "#2a1718"; ctx.fill(); ctx.strokeStyle = COL.teacher; ctx.stroke();
      text("avg", ax, ay + 4, { w: 700, s: 11, c: COL.ink, a: "center" });
      text(`~${B.lat_ms.ensemble.toFixed(1)} ms on a GPU`, ax, ay + 32, { s: 11, c: COL.muted, a: "center" });
      const sx = ax + 60, sw = 120, sh = 70, sy = ay - 35;
      arrow(ax + 18, ay, sx - 6, ay, COL.teacher, tt);
      text("soft targets", (ax + sx) / 2 + 8, ay - 12, { s: 11, c: COL.teacher, a: "center" });
      rrect(sx, sy, sw, sh, 10, "#2a2416", COL.student);
      for (let k = 0; k < 6; k++) { ctx.strokeStyle = COL.student; ctx.globalAlpha = 0.5 + 0.5 * Math.sin(tt * 4 + k); ctx.beginPath(); ctx.moveTo(sx + 14 + k * 17, sy + 12); ctx.lineTo(sx + 20 + k * 17, sy + sh - 12); ctx.stroke(); }
      ctx.globalAlpha = 1;
      text("Student: 1 transformer, same size", sx + sw / 2, sy - 10, { w: 650, s: 12, c: COL.student, a: "center" });
      text(`~${B.lat_ms.student} ms (modelled)`, sx + sw / 2, sy + sh + 16, { s: 11, c: COL.muted, a: "center" });
      // ---- signal kept (bottom left)
      const gx = 30, gy = H * 0.52, gw = Math.min(420, W * 0.4);
      text("How much signal does the student keep? (held-out day)", gx, gy, { w: 650, s: 13, c: COL.ink });
      [["1 s ahead", B.ic_1s], ["5 s ahead", B.ic_5s]].forEach(([lab, v], i) => {
        const y = gy + 22 + i * 62, sc = gw / 0.32;
        text(lab, gx, y + 12, { s: 12 });
        rrect(gx + 80, y, v.ensemble * sc, 16, 4, COL.teacher); text(`ensemble ${v.ensemble.toFixed(3)}`, gx + 86 + v.ensemble * sc, y + 12, { s: 12, c: COL.ink });
        rrect(gx + 80, y + 22, v.student * sc, 16, 4, COL.student); text(`student ${v.student.toFixed(3)}  (${(100 * v.student / v.ensemble).toFixed(1)}% kept)`, gx + 86 + v.student * sc, y + 34, { s: 12, c: COL.ink });
      });
      text(`A uniformly slightly worse copy: the ensemble is better in ${B.markets_won[0]} of ${B.markets_won[1]} markets and ${B.hours_won[0]} of ${B.hours_won[1]} hours.`, gx, gy + 152, { s: 12, c: COL.ink2 });
      // ---- seesaw: speed gained vs accuracy given up (right)
      const nas = S.market === "nas";
      const left = nas ? 1.0 : B.speed_gain_ic, right = nas ? 0.0 : B.ic_lead;   // relative weights
      const target = nas ? -0.32 : Math.max(-0.32, Math.min(0.32, 0.32 * (right - left) / Math.max(left, right)));
      S.tilt += (target - S.tilt) * 0.06;
      const cx = W * 0.77, cy = H * 0.46, L = Math.min(170, W * 0.14);
      text("Is the speed worth it?", cx, H * 0.1, { w: 700, s: 16, c: COL.ink, a: "center" });
      text(nas ? "Nasdaq order book (this project)" : "Prediction market, 9M transformer", cx, H * 0.1 + 20, { s: 13, c: COL.ink2, a: "center" });
      ctx.fillStyle = "#3a3d42"; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx - 22, cy + 46); ctx.lineTo(cx + 22, cy + 46); ctx.fill();
      ctx.save(); ctx.translate(cx, cy); ctx.rotate(S.tilt);
      ctx.strokeStyle = COL.ink2; ctx.lineWidth = 5; ctx.beginPath(); ctx.moveTo(-L, 0); ctx.lineTo(L, 0); ctx.stroke();
      ctx.restore();
      const end = sgn => [cx + sgn * L * Math.cos(S.tilt), cy + sgn * L * Math.sin(S.tilt)];
      const pan = ([x, y], color, title, val, sub) => {
        ctx.strokeStyle = COL.muted; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y + 26); ctx.stroke();
        rrect(x - 100, y + 26, 200, 74, 10, "#1d2024", color);
        text(title, x, y + 44, { w: 650, s: 12, c: color, a: "center" });
        text(val, x, y + 68, { w: 750, s: 17, c: COL.ink, a: "center" });
        text(sub, x, y + 88, { s: 11, c: COL.muted, a: "center" });
      };
      if (nas) {
        pan(end(-1), COL.good, "speed gained", "35% of moves", "come before DeepLOB answers");
        pan(end(1), COL.bad, "accuracy given up", "none", "student 66.5% vs DeepLOB 66.3%");
      } else {
        pan(end(-1), COL.good, "speed gained", `+${B.speed_gain_ic.toFixed(4)} IC`, `0.7 ms × ${B.ic_decay_per_ms} IC per ms`);
        pan(end(1), COL.bad, "accuracy given up", `−${B.ic_lead.toFixed(4)} IC`, "ensemble's lead at 1 s");
      }
      const N = DD.nasdaq_speed;
      panel.querySelector("#eWhy").innerHTML = nas
        ? `<b style="color:#2fbf71">Speed wins.</b> On Nasdaq ${Math.round(100 * N.share_moves_within_1ms)}% of moves come within 1 ms, and those are the predictable ones (${(100 * N.acc_within_1ms).toFixed(0)}% accuracy). A 1.5 µs student acts on them; DeepLOB (1.76 ms) cannot. With the 2-tick rule: Mini-DeepLOB +$${(N.pnl_rule.raw_conv / 1000).toFixed(1)}k/day vs DeepLOB +$${(N.pnl_rule.deeplob / 1000).toFixed(1)}k/day.`
        : `<b style="color:#ef5350">Accuracy wins.</b> Here the signal fades slowly (about ${B.ic_decay_per_ms} IC per ms), so the student's 0.7 ms head start buys +${B.speed_gain_ic} IC while its copy loses ${B.ic_lead}: the ensemble is worth ~${Math.round(B.ic_lead / B.speed_gain_ic)}× more. <b>Distil for speed only when the signal decays faster than the time you save.</b>`;
    },
  };

  const SCENES = { A, B, C, D, E };
  const now = () => performance.now() / 1000;
  function loop() {
    const r = size(); ctx.clearRect(0, 0, r.width, r.height);
    scene.draw(r, now() - t0 + (S.offset || 0), ctx, panel);
    raf = requestAnimationFrame(loop);
  }
  window.INTRO = {
    keys: ["A", "B", "C", "D", "E"],
    caption: k => SCENES[k].caption,
    start(k, canvas, panelEl) {
      window.INTRO.stop();
      cv = canvas; ctx = cv.getContext("2d"); panel = panelEl; scene = SCENES[k]; t0 = 0;
      scene.init(panel, ctx); raf = requestAnimationFrame(loop);
    },
    // extension hook: extra scenes (e.g. a private one) register here and reuse the drawing helpers
    register(k, sc) { SCENES[k] = sc; },
    has: k => !!SCENES[k],
    h: { text: (...a) => text(...a), rrect: (...a) => rrect(...a), arrow: (...a) => arrow(...a), COL, FONT },
    stop() { if (raf) cancelAnimationFrame(raf); raf = null; },
  };
})();
