"""Build the final-presentation deck "Distillation Learning for HFT" in the style of the Robotics Studio decks
(13.33 x 7.5 in, Calibri, navy title panel, numbered navy titles, blue tag, navy header bars, captioned figures).

The template file supplies the theme; all its slides are removed and the deck is drawn with python-pptx.
Nasdaq figures come from slides/figures (make_figures.py) and the poster; the Kalshi section reads
slides/private/kalshi.json and its images (private project: kept out of the public repository).

    python slides/build_deck.py      -> slides/DistillationLearning_HFT.pptx
"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = Path.home() / "Library/CloudStorage/OneDrive-Personal/Columbia University/RoboticsStudio/Simulation_CheetahRobot.pptx"
FIG, POSTER, PRIV = REPO / "slides" / "figures", REPO / "poster" / "figures", REPO / "slides" / "private"
import sys
STATIC = "--static" in sys.argv          # PDF version: animated GIFs replaced by their final frame
OUT = REPO / "slides" / ("DistillationLearning_HFT_static.pptx" if STATIC else "DistillationLearning_HFT.pptx")

NAVY, BLUE, LBLUE, ORANGE = "1F3864", "2E75B6", "9DC3E6", "F4B183"
INK, MUTED, FAINT, PANEL, RULE, PALE = "262626", "595959", "8C8C8C", "F2F5FA", "D0D7E5", "D9E2F3"
RED, GREEN, GOLD = "C0504D", "3A9E6E", "C98E00"


def rgb(h):
    return RGBColor.from_string(h)


prs = Presentation(TEMPLATE)
for sid in list(prs.slides._sldIdLst):            # keep the theme, drop the template's slides
    prs.part.drop_rel(sid.get(qn("r:id")))
    prs.slides._sldIdLst.remove(sid)
LAYOUT = prs.slide_layouts[0]
N = [0]


def text(slide, x, y, w, h, paras, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         bullet=False, space=4, italic=False, name=None):
    """paras: str | list of (str | list of (text, opts)). opts: size, color, bold, italic."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    if isinstance(paras, str):
        paras = [paras]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space)
        runs = [(p, {})] if isinstance(p, str) else p
        for t, o in runs:
            r = para.add_run()
            r.text = t
            f = r.font
            f.name = "Calibri"
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
        if bullet:
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.22)))
            pPr.set("indent", str(-Inches(0.2)))
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
            pPr.append(bu)
    return tb


def box(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def header_bar(slide, x, y, w, label):
    box(slide, x, y, w, 0.32, NAVY)
    text(slide, x, y, w, 0.32, label, size=12, color="FFFFFF", bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def picture(slide, path, x, y, w=None, h=None, caption=None):
    path = Path(path)
    if STATIC and path.suffix == ".gif" and (path.parent / (path.stem + "_final.png")).exists():
        path = path.parent / (path.stem + "_final.png")
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if caption:
        text(slide, x, y + pic.height / 914400 + 0.05, pic.width / 914400, 0.28, caption, size=10, color=MUTED)
    return pic


def new_slide(title, subtitle=None, tag=None):
    s = prs.slides.add_slide(LAYOUT)
    N[0] += 1
    text(s, 0.5, 0.2, 8.6, 0.6, [[(f"{N[0]}   ", {"color": LBLUE}), (title, {"color": NAVY})]], size=30, bold=True, name="Title")
    if subtitle:
        text(s, 0.5, 0.95, 12.33, 0.35, subtitle, size=14, color=MUTED)
    if tag:
        box(s, 9.23, 0.27, 3.6, 0.42, BLUE)
        text(s, 9.23, 0.27, 3.6, 0.42, tag, size=12, color="FFFFFF", bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 12.4, 7.05, 0.6, 0.3, str(N[0]), size=10, color=FAINT, align=PP_ALIGN.RIGHT)
    return s


def footnote(s, t, y=6.85):
    text(s, 0.5, y, 12.3, 0.3, t, size=11, color=MUTED)


def table(s, x, y, w, rows, col_w=None, size=11, h_row=0.3, bold_rows=()):
    nr, nc = len(rows), len(rows[0])
    gt = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(h_row * nr)).table
    if col_w:
        for j, cw in enumerate(col_w):
            gt.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = gt.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(NAVY if i == 0 else ("FFFFFF" if i % 2 else PANEL))
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.03)
            tf = c.text_frame
            tf.paragraphs[0].text = ""
            r = tf.paragraphs[0].add_run()
            r.text = str(val)
            r.font.size = Pt(size)
            r.font.name = "Calibri"
            r.font.bold = i == 0 or i in bold_rows
            r.font.color.rgb = rgb("FFFFFF" if i == 0 else INK)
            tf.paragraphs[0].alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
    return gt


def stat(s, x, y, w, big, label, color=NAVY):
    box(s, x, y, w, 1.25, PANEL)
    text(s, x + 0.15, y + 0.1, w - 0.3, 0.6, big, size=30, bold=True, color=color)
    text(s, x + 0.15, y + 0.72, w - 0.3, 0.5, label, size=11, color=MUTED)


def flow(s, x, y, items, w=2.6, h=1.05, gap=0.45):
    """Boxes left to right with arrows: items = [(title, body, fill)]."""
    for k, (t, b, fill) in enumerate(items):
        bx = x + k * (w + gap)
        box(s, bx, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        text(s, bx + 0.12, y + 0.08, w - 0.24, 0.3, t, size=13, bold=True, color="FFFFFF")
        text(s, bx + 0.12, y + 0.4, w - 0.24, h - 0.45, b, size=11, color="FFFFFF")
        if k < len(items) - 1:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(bx + w + 0.07), Inches(y + h / 2 - 0.13), Inches(gap - 0.14), Inches(0.26))
            a.fill.solid(); a.fill.fore_color.rgb = rgb(FAINT); a.line.fill.background()


# ============================================================================================ 1 title
s = prs.slides.add_slide(LAYOUT)
N[0] += 1
box(s, 0, 0, 7.0, 7.5, NAVY)
text(s, 0.67, 1.3, 6.0, 0.3, "STAT UN3108 Applied Deep Learning & AI · Final project", size=14, bold=True, color=ORANGE)
text(s, 0.67, 1.7, 6.0, 1.4, ["Distillation Learning", "for HFT"], size=36, bold=True, color="FFFFFF", space=0)
text(s, 0.67, 3.25, 5.8, 0.9, "Making deep order-book models fast enough to trade: distil a slow teacher into a microsecond "
     "student, and find out when speed is worth more than accuracy.", size=14, color=PALE)
text(s, 0.67, 4.3, 6.0, 0.95, ["Nasdaq TotalView-ITCH (QQQ, PYPL, NVDA) and Kalshi BTC 15-minute contracts",
                               "Columbia University, Fall 2026"], size=12, color=PALE)
text(s, 0.67, 5.6, 6.0, 0.3, "Jack Fanshawe", size=12, bold=True, color="FFFFFF")
box(s, 9.23, 0.27, 3.6, 0.42, BLUE)
text(s, 9.23, 0.27, 3.6, 0.42, "Final presentation · Dec 10", size=12, bold=True, color="FFFFFF", align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
picture(s, FIG / "race_final.png", 7.4, 1.6, w=5.6, caption="Replayed market making on held-out Nasdaq data: fast distilled students vs DeepLOB")
text(s, 12.4, 7.05, 0.6, 0.3, "1", size=10, color=FAINT, align=PP_ALIGN.RIGHT)

# ============================================================================================ 2 E[V] vs E[V|fill]
s = new_slide("Why market makers lose money", "Profit is not E[V]: a resting quote is filled mostly when someone knows more than we do", "Motivation")
header_bar(s, 0.5, 1.5, 5.6, "The naive view")
text(s, 0.5, 1.95, 5.6, 0.9, [[("E[profit per fill] = E[V] = half-spread", {"bold": True, "size": 16})],
                               "Quote on both sides, earn half the spread on every fill."], size=13)
header_bar(s, 0.5, 2.95, 5.6, "What actually happens")
text(s, 0.5, 3.4, 5.6, 1.0, [[("E[profit per fill] = E[V | fill]", {"bold": True, "size": 16})],
                              [("= half-spread − E[adverse move | fill]", {"bold": True, "size": 16})]], size=13)
text(s, 0.5, 4.35, 5.6, 2.0, ["Our quote rests in the book; we do not choose when we trade.",
                              "Counterparties hit it when they have information: the price then moves through us.",
                              "That is adverse selection, and it happens when we are too slow to pull a stale quote.",
                              "So a model that predicts the next move only helps if it answers in time."], size=13, bullet=True)
picture(s, FIG / "adverse.png", 6.45, 1.45, w=6.4, caption="Naive maker on QQQ, Dec 16 2025 (held out): the half-spread earned is lost within ~1 ms of the fill")
footnote(s, "Fills from real displayed trades, front of queue, 1-lot quotes at the best bid and ask; mid-price mark-out.")

# ============================================================================================ 3 speed
s = new_slide("Speed decides who gets picked off", "Most of the predictable moves happen within a millisecond", "Motivation")
picture(s, FIG / "speed.png", 0.5, 1.45, w=6.9)
text(s, 7.75, 1.5, 5.1, 0.32, "The trade-off", size=16, bold=True, color=NAVY)
text(s, 7.75, 1.95, 5.1, 2.6, ["35% of mid-price moves come within 1 ms of a book update, and those are the most predictable ones (80% accuracy).",
                               "DeepLOB, the standard deep order-book model, takes 1.76 ms per prediction on a CPU core: 39% of moves are gone before it answers.",
                               "Bigger and deeper models are more accurate but slower."], size=13, bullet=True)
box(s, 7.75, 4.65, 5.1, 1.55, PANEL)
text(s, 7.95, 4.78, 4.7, 1.3, [[("Question: ", {"bold": True, "color": NAVY}), ("can a tiny, fast student learn to copy a slow, accurate teacher, keeping the accuracy but answering in microseconds?", {})],
                               [("That is knowledge distillation.", {"bold": True, "color": NAVY})]], size=14)
footnote(s, "Time to the next mid move: all book updates on Dec 16-18 2025 (QQQ, PYPL, NVDA). Latencies: batch 1, one CPU core (Apple M1 Max).")

# ============================================================================================ 4 distillation
s = new_slide("Knowledge distillation", "Train a small student on the teacher's probabilities instead of only the 0/1 outcome", "Method")
flow(s, 0.5, 1.6, [("Teacher (slow)", "DeepLOB (61k weights, 1.76 ms) and LightGBM: accurate, too slow to trade", "8B2E2C"),
                   ("Soft labels", "P(price goes up) for every training example, e.g. 0.68 instead of a 0/1 coin flip", "5B4A8F"),
                   ("Student (fast)", "Trained on 50% true labels + 50% teacher probabilities", "7F6000"),
                   ("Deploy", "Plain C, int8, pruned: 0.2-1.5 µs per prediction", NAVY)], w=2.75, h=1.25, gap=0.42)
text(s, 0.5, 3.15, 12.3, 0.4, [[("Loss: ", {"bold": True}), ("L = α · CE(y, p_student) + (1 − α) · CE(p_teacher, p_student),  α = 0.5", {})]], size=15)
header_bar(s, 0.5, 3.75, 6.0, "Student 1: Feature MLP")
text(s, 0.5, 4.2, 6.0, 1.6, ["34 hand-made order-flow features (queue imbalance, order flow over 10 ms, spread, …)",
                             "Two hidden layers (64, 32): 4,654 weights",
                             "0.49 µs in plain C, 0.23 µs pruned + int8"], size=13, bullet=True)
header_bar(s, 6.83, 3.75, 6.0, "Student 2: Mini-DeepLOB")
text(s, 6.83, 4.2, 6.0, 1.6, ["The same features plus the raw book: last 10 updates × top 5 levels",
                              "Two small 1-D convolutions over time, then (64, 32): 8,414 weights",
                              "1.53 µs in plain C, 0.58 µs pruned + int8"], size=13, bullet=True)
stat(s, 0.5, 5.45, 3.9, "61,490 → 8,414", "weights: DeepLOB teacher → Mini-DeepLOB student")
stat(s, 4.72, 5.45, 3.9, "1,764 → 1.5 µs", "latency per prediction, one CPU core", color=GOLD)
stat(s, 8.94, 5.45, 3.9, "50 / 50", "true labels / teacher probabilities in the loss")
footnote(s, "Hinton, Vinyals & Dean (2015); Buciluă, Caruana & Niculescu-Mizil (2006). Every choice made on the validation day; test and untouched days reported once.", y=6.88)

# ============================================================================================ 5 DeepLOB
s = new_slide("DeepLOB: convolving the order book", "Zhang, Zohren & Roberts (2019): the standard deep model for limit-order-book prediction", "DeepLOB")
picture(s, FIG / "deeplob_input.png", 0.5, 1.4, w=5.9)
text(s, 6.75, 1.45, 6.1, 0.32, "How the convolutions read the book", size=16, bold=True, color=NAVY)
text(s, 6.75, 1.9, 6.1, 2.6, ["1×2, stride 2: combines the price and size of each quote",
                              "1×2 again: combines the ask and bid side of each level (an imbalance)",
                              "1×10: summarises all 10 levels into one feature per time step",
                              "4×1 kernels in every block mix 4 consecutive updates in time",
                              "Inception (3×1, 5×1, pool) gives several time scales; the LSTM reads the sequence"], size=13, bullet=True)
picture(s, FIG / "deeplob_arch.png", 6.7, 4.45, w=6.15)
footnote(s, "Paper size: 61,490 weights, 24.5M multiply-adds per prediction. Batch-1 latency 1.76 ms (PyTorch, one CPU core), 0.49 ms (ONNX Runtime, 4 threads).")

# ============================================================================================ 6 results: reproduction + Nasdaq
s = new_slide("DeepLOB results", "Reproduced on the paper's FI-2010 benchmark, then re-trained on Nasdaq data at event time", "DeepLOB")
header_bar(s, 0.5, 1.5, 6.0, "FI-2010, Table II (weighted F1, %)")
table(s, 0.5, 1.9, 6.0, [["Horizon k", "Paper", "Ours (3 seeds)", "Gap"],
                         ["10", "83.40", "82.08 [81.93, 82.21]", "−1.3"],
                         ["20", "72.82", "72.38 [72.00, 73.02]", "−0.4"],
                         ["50", "80.35", "78.62 [78.32, 78.86]", "−1.7"]], col_w=[1.2, 1.2, 2.4, 1.2], size=12)
text(s, 0.5, 3.25, 6.0, 1.6, ["Within 0.4-1.7 F1 points, including the paper's odd pattern (k = 20 hardest)",
                              "Paper's 0.253 ms is batched GPU throughput; one prediction on a CPU takes 1.76 ms"], size=12, bullet=True)
header_bar(s, 6.83, 1.5, 6.0, "Nasdaq ITCH: next mid-price move (up / down)")
table(s, 6.83, 1.9, 6.0, [["Model", "Weights", "Test acc.", "Latency"],
                          ["DeepLOB (3 seeds)", "61,490", "66.26%", "1.76 ms"],
                          ["LightGBM", "386 trees", "66.29%", "27 µs"],
                          ["Logistic regression", "35", "63.80%", "<1 µs"],
                          ["Queue-imbalance rule", "0", "62.61%", "–"]], col_w=[2.3, 1.2, 1.25, 1.25], size=12)
text(s, 6.83, 3.65, 6.0, 1.6, ["QQQ, PYPL, NVDA. Train Dec 8-10 2025, validate Dec 11, test Dec 12",
                               "Untouched: Dec 16-18 2025 + Jun 12 2026 (3.2M rows), never used for any choice",
                               "DeepLOB is no more accurate than trees on 34 features, and 65× slower"], size=12, bullet=True)
stat(s, 0.5, 5.15, 3.9, "~66%", "is the ceiling: each move is mostly noise")
stat(s, 4.72, 5.15, 3.9, "1.76 ms", "DeepLOB per prediction: too slow for 39% of moves", color=RED)
stat(s, 8.94, 5.15, 3.9, "2.4M", "training rows: plenty for a 61k-weight model")

# ============================================================================================ 7 distilled students
s = new_slide("Distilled students match DeepLOB", "Distillation lifts both students; Mini-DeepLOB ends above its teacher at ~1/1,000 of the latency", "Distillation")
picture(s, POSTER / "distillation.png", 0.5, 1.4, w=8.3)
picture(s, POSTER / "pareto.png", 0.5, 4.15, w=8.3)
stat(s, 9.15, 1.5, 3.7, "66.5%", "Mini-DeepLOB distilled from DeepLOB + LightGBM (DeepLOB: 66.3%)", color=GOLD)
stat(s, 9.15, 2.95, 3.7, "1.5 µs", "its latency in plain C (DeepLOB: 1,764 µs)", color=GOLD)
stat(s, 9.15, 4.4, 3.7, "+0.4-0.5", "points from distillation vs the same student trained alone")
footnote(s, "Test day Dec 12, mean of 3 seeds. Bottom: accuracy vs batch-1 latency (log scale). Teacher-labelled extra data lifts Mini-DeepLOB to 66.7% (66.2% untouched).")

# ============================================================================================ 8 quick sim
s = new_slide("Does the speed make money?", "A replayed market-making simulation with each model acting after its own latency", "Trading")
picture(s, FIG / "race.gif", 0.5, 1.4, w=7.6, caption="Two held-out minutes (QQQ, Dec 16 2025): live demo in demo/trading.html")
header_bar(s, 8.45, 1.45, 4.4, "4 untouched days, $ per day")
table(s, 8.45, 1.85, 4.4, [["Strategy", "Spread ≥ 2 ticks"],
                           ["Mini-DeepLOB (1.5 µs)", "+5.7k"], ["Feature MLP (0.5 µs)", "+4.9k"], ["LightGBM (27 µs)", "+8.0k"],
                           ["DeepLOB, ONNX (0.49 ms)", "+4.8k"], ["DeepLOB (1.76 ms)", "+3.2k"], ["Random side", "−2.6k"], ["No model", "−8.9k"]],
      col_w=[2.9, 1.5], size=12)
text(s, 8.45, 4.45, 4.4, 1.9, ["Always quoting loses money; quoting only at 2-tick spreads makes every model profitable",
                               "Every model beats the random control (95% CI)",
                               "Students vs DeepLOB: consistent, but within the noise of 4 days"], size=12, bullet=True)
footnote(s, "Fills from real displayed trades, front of queue, 1 s mark-out, 100-share lot, 10 µs network. CIs: paired 30-minute block bootstrap.")

# ============================================================================================ 9 small model limits
s = new_slide("A 60k-weight model leaves little to tune", "Eight distillation methods, compression and fine-tuning: the student barely loses, but nothing adds much", "Distillation")
picture(s, POSTER / "distill_methods.png", 0.5, 1.4, w=5.9)
picture(s, POSTER / "why_kd.png", 0.5, 4.45, w=5.9, caption="Distillation gain: up/down (solid) vs down/flat/up (hatched)")
text(s, 7.15, 1.45, 5.7, 0.32, "What we learned", size=16, bold=True, color=NAVY)
text(s, 7.15, 1.9, 5.7, 3.2, ["Temperature, logit matching, born-again and tree students: no gain",
                              "Up/down vs down/flat/up: distillation helps less with 3 classes, so it works by removing label noise, not Hinton's \"dark knowledge\"",
                              "Pre-training on 16 other stocks, then fine-tuning: 66.06% vs 66.26% from scratch (3 seeds each)",
                              "Pruning: 17-21% of the weights are enough; int8 costs ≤ 0.07 points",
                              "The Feature MLP sits within 0.002 log-loss of its scaling floor"], size=13, bullet=True)
box(s, 7.15, 5.25, 5.7, 1.05, PANEL)
text(s, 7.35, 5.35, 5.3, 0.9, [[("Takeaway: ", {"bold": True, "color": NAVY}),
                                ("with a small teacher and plenty of data, distillation is about keeping accuracy at microsecond speed, not about gaining accuracy.", {})]], size=13)

# ============================================================================================ Kalshi section (private)
if (PRIV / "kalshi_slides.py").exists():
    sys.path.insert(0, str(PRIV))
    import kalshi_slides
    kalshi_slides.build(globals())
else:
    s = new_slide("Scaling up: a live trading ensemble", "Kalshi BTC section is built from private files (slides/private/), not in the public repo", "Kalshi BTC")

# ============================================================================================ conclusions
s = new_slide("Conclusions", "Distil for speed when the signal decays faster than the time you save", "Summary")
header_bar(s, 0.5, 1.5, 3.9, "Nasdaq order book")
text(s, 0.5, 1.95, 3.9, 3.0, ["Students keep DeepLOB's accuracy at ~1/1,000 of its latency",
                              "35% of moves come within 1 ms, so speed wins: students out-earn DeepLOB",
                              "A small teacher with plenty of data leaves little for fancier distillation"], size=13, bullet=True)
header_bar(s, 4.72, 1.5, 3.9, "Kalshi BTC ensemble")
text(s, 4.72, 1.95, 3.9, 3.0, ["One 9M transformer keeps ~99% of a 36.6M-weight ensemble's forecast quality",
                               "But in simulation its fills are worse: small forecast gaps matter in a competitive market",
                               "The signal decays slowly, so accuracy is worth ~5× the student's 0.7 ms"], size=13, bullet=True)
header_bar(s, 8.94, 1.5, 3.9, "Why distillation works here")
text(s, 8.94, 1.95, 3.9, 3.0, ["Not \"dark knowledge\": with up/down there is none",
                               "The teacher's probability is a de-noised label; outcomes are mostly luck",
                               "So the best methods add more probability information (extra teacher-labelled data)"], size=13, bullet=True)
box(s, 0.5, 5.0, 12.33, 0.95, PANEL)
text(s, 0.7, 5.12, 11.9, 1.05, [[("Future work: ", {"bold": True, "color": NAVY}),
                                 ("a larger raw-book student (still improving with size), more untouched days for the trading test, "
                                  "and distilling the Kalshi ensemble with teacher labels at every timestep.", {})]], size=14)
footnote(s, "Code and results: github.com/jfanshawe2/DeepLearningAI · Live demo: demo/trading.html")

prs.save(OUT)
print("wrote", OUT, "slides:", len(prs.slides))
