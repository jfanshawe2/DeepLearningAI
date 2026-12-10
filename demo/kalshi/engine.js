// Minimal scene engine for the Kalshi replay: canvas loop, drawing helpers and the INTRO.register API the replay uses.
(() => {
  const COL = { ink: "#f1f0ec", ink2: "#b9b8b1", muted: "#7c7b76", grid: "#2a2c30", accent: "#3d8bfd" };
  const FONT = (w, s) => `${w} ${s}px -apple-system, "Helvetica Neue", Arial`;
  let raf = null, ctx = null, cv = null, panel = null, scene = null;
  const SCENES = {};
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
  const now = () => performance.now() / 1000;
  function loop() { const r = size(); ctx.clearRect(0, 0, r.width, r.height); scene.draw(r, now(), ctx, panel); raf = requestAnimationFrame(loop); }
  window.INTRO = {
    caption: k => SCENES[k].caption,
    start(k, canvas, panelEl) { window.INTRO.stop(); cv = canvas; ctx = cv.getContext("2d"); panel = panelEl; scene = SCENES[k]; scene.init(panel, ctx); raf = requestAnimationFrame(loop); },
    register(k, sc) { SCENES[k] = sc; }, has: k => !!SCENES[k],
    h: { text: (...a) => text(...a), rrect: (...a) => rrect(...a), arrow: () => {}, COL, FONT },
    stop() { if (raf) cancelAnimationFrame(raf); raf = null; },
  };
})();
