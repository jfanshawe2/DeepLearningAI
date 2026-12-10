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

# ============================================================================================ 2 the order book
s = new_slide("How a market maker makes money", "The order book, the bid and the ask, and the spread", "Background")
picture(s, FIG / "book.png", 0.5, 1.4, w=6.4, caption="An order book (illustrative prices)")
text(s, 7.3, 1.5, 5.55, 0.32, "Reading the book", size=16, bold=True, color=NAVY)
text(s, 7.3, 1.95, 5.55, 2.4, ["Everyone who wants to trade later leaves a resting order: buy orders (bids) below, sell orders (asks) above",
                               "Bid: the best price you can sell at right now. Ask: the best price you can buy at",
                               "Spread: the gap between them. Mid-price: halfway between"], size=14, bullet=True)
text(s, 7.3, 3.85, 5.55, 0.32, "What a market maker does", size=16, bold=True, color=NAVY)
text(s, 7.3, 4.3, 5.55, 1.2, ["Posts both a bid and an ask, and waits to be traded with",
                              "Buy at $100.00, sell at $100.01: it earns the spread for providing liquidity"], size=14, bullet=True)
box(s, 7.3, 5.55, 5.55, 0.95, PANEL)
text(s, 7.5, 5.66, 5.2, 0.8, [[("Naive expectation: ", {"bold": True, "color": NAVY}), ("profit per share traded = E[V] = half the spread", {"bold": True})]], size=15)

# ============================================================================================ 3 adverse selection
s = new_slide("Why market makers get picked off", "Adverse selection: you get filled exactly when the price is about to move against you", "Background")
flow(s, 0.5, 1.5, [("New information", "e.g. a large buyer appears: the price is about to rise", "5B4A8F"),
                   ("Others react first", "Faster traders buy from our old, too-cheap ask", "8B2E2C"),
                   ("We get run over", "We sold just before the price went up", RED)], w=1.85, h=1.45, gap=0.33)
text(s, 0.5, 3.2, 6.2, 0.9, [[("E[profit | filled] = half-spread − E[adverse move | filled]", {"bold": True, "size": 16, "color": NAVY})],
                              "Being late means our quote is stale, and stale quotes get picked off."], size=13)
box(s, 0.5, 4.3, 6.2, 2.15, PANEL)
text(s, 0.7, 4.4, 5.8, 2.0, [[("The fix: predict slightly ahead. ", {"bold": True, "color": NAVY})],
                              [("A deep learning model forecasts the price 250 ms to 1 s ahead from the order book.", {})],
                              [("We move (skew) or pull our quotes to where the price is going, so we are picked off less "
                                "and are no longer only racing on speed.", {})],
                              [("But the forecast has to arrive before the move.", {"bold": True})]], size=14)
picture(s, FIG / "adverse.png", 6.95, 1.45, w=5.9, caption="Naive maker (always quoting) on QQQ, untouched day: the 0.42¢ half-spread is lost within ~10 ms of each fill")
footnote(s, "Fills from real displayed trades, front of the queue, 1-lot quotes at the best bid and ask; price move measured at the mid.")

# ============================================================================================ 4 DeepLOB: what it is
s = new_slide("DeepLOB: reading the order book", "Step one: reproduce Zhang, Zohren & Roberts (2019), the standard deep model for this task", "DeepLOB")
picture(s, FIG / "deeplob_input.png", 0.5, 1.4, w=5.9)
flow(s, 6.75, 1.45, [("In", "Last 100 book updates × 10 levels × price and size, both sides: a 100 × 40 'image'", NAVY),
                     ("Out", "P(mid-price goes up) at a horizon ahead: the next mid move", "7F6000")], w=2.85, h=1.35, gap=0.4)
text(s, 6.75, 3.0, 6.1, 1.6, ["Convolutions combine each level's price and size, then bid against ask, then all 10 levels",
                              "An LSTM reads the 100 steps in order, a softmax gives up / down"], size=13, bullet=True)
picture(s, FIG / "deeplob_arch.png", 6.7, 4.2, w=6.15)
footnote(s, "Horizon: the paper predicts k updates ahead on FI-2010; on Nasdaq we predict the direction of the next mid-price change, in event time. 61,490 weights.")

# ============================================================================================ 5 DeepLOB results
s = new_slide("DeepLOB results", "Reproduced on the paper's benchmark, then re-trained on Nasdaq order books", "DeepLOB")
header_bar(s, 0.5, 1.5, 6.0, "Paper's data (FI-2010): weighted F1, %")
table(s, 0.5, 1.9, 6.0, [["Horizon (updates ahead)", "Paper", "Ours (3 seeds)"],
                         ["10", "83.4", "82.1"], ["20", "72.8", "72.4"], ["50", "80.4", "78.6"]], col_w=[2.6, 1.4, 2.0], size=13)
text(s, 0.5, 3.25, 6.0, 0.8, ["Reproduced within 0.4-1.7 points, including the paper's odd dip at 20"], size=13, bullet=True)
header_bar(s, 6.83, 1.5, 6.0, "Nasdaq (QQQ, PYPL, NVDA): next move up or down")
table(s, 6.83, 1.9, 6.0, [["Model", "Accuracy", "Time per forecast"],
                          ["DeepLOB", "66.3%", "1.76 ms"], ["LightGBM (trees)", "66.3%", "27 µs"],
                          ["Logistic regression", "63.8%", "<1 µs"], ["Queue-imbalance rule", "62.6%", "–"]], col_w=[2.6, 1.4, 2.0], size=13)
text(s, 6.83, 3.55, 6.0, 0.8, ["Train Dec 8-10 2025, test Dec 12; 4 more untouched days never used for any choice"], size=13, bullet=True)
stat(s, 0.5, 4.75, 3.9, "~66%", "the ceiling: each single move is mostly noise")
stat(s, 4.72, 4.75, 3.9, "1.76 ms", "per DeepLOB forecast on one CPU core", color=RED)
stat(s, 8.94, 4.75, 3.9, "2.4M", "training examples")

# ============================================================================================ 6 speed
s = new_slide("DeepLOB is too slow to trade", "On over a third of moves, the price has already moved before DeepLOB answers", "Speed")
picture(s, FIG / "speed.png", 0.5, 1.45, w=6.9)
text(s, 7.75, 1.5, 5.1, 2.6, ["35% of mid-price moves come within 1 ms of a book update, and they are the most predictable ones (80% accuracy)",
                              "DeepLOB needs 1.76 ms: 39% of moves are gone before it answers",
                              "Its forecast arrives after the fast traders have already picked off our stale quote"], size=14, bullet=True)
box(s, 7.75, 4.4, 5.1, 1.75, PANEL)
text(s, 7.95, 4.52, 4.7, 1.55, [[("Question: ", {"bold": True, "color": NAVY}),
                                 ("can a tiny student copy the slow teacher, keep its accuracy, and answer in microseconds?", {})],
                                [("That is knowledge distillation.", {"bold": True, "color": NAVY})]], size=15)
footnote(s, "Time to the next mid move: all book updates on Dec 16-18 2025 (QQQ, PYPL, NVDA). Latency: one forecast at a time, one CPU core (Apple M1 Max).")

# ============================================================================================ 7 distillation
s = new_slide("Knowledge distillation", "Train a small, fast student on the teacher's probabilities as well as the real outcomes", "Method")
flow(s, 0.5, 1.5, [("Teacher (slow)", "DeepLOB: 61k weights, 1.76 ms. Accurate but too slow", "8B2E2C"),
                   ("Soft label", "P(up) = 0.68 for this book state, instead of a noisy 1 or 0", "5B4A8F"),
                   ("Student (fast)", "Learns from both the real outcome and the teacher", "7F6000"),
                   ("Deploy", "Plain C code: 0.5-1.5 µs per forecast", NAVY)], w=2.75, h=1.2, gap=0.42)
text(s, 0.5, 2.95, 12.3, 0.45, [[("Loss:  L = α · CE(y, p_student) + (1 − α) · CE(p_teacher, p_student),   α = 0.5", {"bold": True, "color": NAVY})]], size=17)
text(s, 0.5, 3.45, 12.3, 1.1, ["CE is cross-entropy (log loss), the usual classification loss: CE(q, p) = −[q log p + (1 − q) log(1 − p)]. Not L1 / L2 / MSE",
                               "First term: student vs the real outcome y (0 or 1). Second term: student vs the teacher's probability",
                               "α = 0.5 weights them equally; chosen on the validation day (teacher only, α = 0, was worse)"], size=13, bullet=True)
header_bar(s, 0.5, 4.75, 6.0, "Student 1: Feature MLP")
text(s, 0.5, 5.15, 6.0, 1.3, ["34 hand-made order-flow features (queue imbalance, recent order flow, spread, ...)",
                              "Two small layers: 4,654 weights, 0.49 µs"], size=13, bullet=True)
header_bar(s, 6.83, 4.75, 6.0, "Student 2: Mini-DeepLOB")
text(s, 6.83, 5.15, 6.0, 1.3, ["A tiny DeepLOB: small convolutions over the last 10 updates × top 5 levels, plus the features",
                               "8,414 weights (DeepLOB: 61,490), 1.53 µs"], size=13, bullet=True)
footnote(s, "Hinton, Vinyals & Dean (2015); Buciluă, Caruana & Niculescu-Mizil (2006). Teachers: DeepLOB and LightGBM; their average is used for Mini-DeepLOB.")

# ============================================================================================ 8 methods: what the student learns from
def cards(s, items, cols, y0=1.5, w=None, h=1.6, gap=0.33):
    w = w or (12.33 - gap * (cols - 1)) / cols
    for k, (t, how, res, col) in enumerate(items):
        x, y = 0.5 + (k % cols) * (w + gap), y0 + (k // cols) * (h + 0.3)
        header_bar(s, x, y, w, t)
        box(s, x, y + 0.32, w, h, PANEL)
        text(s, x + 0.15, y + 0.42, w - 0.3, h - 0.65, how, size=13)
        text(s, x + 0.15, y + h - 0.12, w - 0.3, 0.38, res, size=14, bold=True, color=col)

s = new_slide("Distillation methods", "Different ways for the student to learn from the teacher. Gain in accuracy points (Mini-DeepLOB, test day)", "Methods")
cards(s, [("Soft labels (Hinton 2015)", "Train on the teacher's probability mixed 50/50 with the real outcome. The baseline method", "+0.4 vs no teacher", GREEN),
          ("Teacher-labelled extra data", "Let the teacher label 1.8M extra book updates we had no labels for; train the student on them too", "+0.26 more: best (66.7%)", GREEN),
          ("Copy the teacher's features (FitNets)", "Also match DeepLOB's internal LSTM state, not just its output (DistilBERT does this with hidden states)", "+0.12 more", GREEN),
          ("Temperature", "Soften the teacher's probabilities (τ = 4) so small differences count more", "≈ 0", MUTED),
          ("Logit matching", "Match the teacher's raw scores (logits) with a squared-error loss instead of cross-entropy", "≈ 0", MUTED),
          ("Born-again", "Use the trained student as the teacher for a second student", "≈ 0", MUTED)], cols=3, h=1.85)
footnote(s, "Mean of 3 seeds. Methods after the first are measured against standard soft-label distillation. Feature MLP: same pattern, smaller gains.")

# ============================================================================================ 9 compression
s = new_slide("Compression: smaller still", "Cut weights and precision after distillation, and check what accuracy it costs", "Methods")
cards(s, [("Lottery-ticket pruning", "Remove the 20% smallest weights, rewind to early training, retrain; repeat", "17-21% of weights keep full accuracy", GREEN),
          ("int8 quantisation", "Store weights as 8-bit integers instead of 32-bit floats (clip the first layer)", "≤ 0.07 points; with pruning 1.5 → 0.6 µs", GREEN),
          ("Prune, then distil (Minitron, 2024)", "Prune in one shot, then fine-tune on the unpruned model's outputs", "+0.04-0.14 vs real labels; below lottery ticket", GOLD),
          ("Quantisation-aware training + distillation", "Train with the integer rounding in the loop, with the teacher's labels", "no gain at int8; int4 costs 1.4-2.8 points", MUTED)], cols=2, h=1.75)
footnote(s, "Frankle & Carbin (2019); Sreenivas et al. (NVIDIA, 2024). Accuracy on the test day, 3 seeds; latency in plain C, one CPU core.")

# ============================================================================================ 10 students vs DeepLOB
s = new_slide("Distilled students vs DeepLOB", "Same accuracy as the teachers at about 1/1,000 of DeepLOB's time per forecast", "Results")
table(s, 0.5, 1.4, 12.33, [["Model", "How it was trained", "Weights", "Test", "Untouched", "Time"],
                           ["DeepLOB (teacher)", "The paper's model on the raw book", "61,490", "66.3%", "65.8%", "1,764 µs"],
                           ["LightGBM (teacher)", "Gradient-boosted trees on the 34 features", "386 trees", "66.3%", "65.9%", "27 µs"],
                           ["Feature MLP", "Real outcomes only", "4,654", "65.7%", "65.1%", "0.49 µs"],
                           ["Feature MLP, distilled", "+ LightGBM's probabilities (soft labels)", "4,654", "66.2%", "65.7%", "0.49 µs"],
                           ["Mini-DeepLOB", "Real outcomes only", "8,414", "66.1%", "–", "1.53 µs"],
                           ["Mini-DeepLOB, distilled", "+ DeepLOB and LightGBM's average probability", "8,414", "66.5%", "65.8%", "1.53 µs"],
                           ["Mini-DeepLOB, + extra teacher data", "+ 1.8M extra updates labelled by the teachers", "8,414", "66.7%", "66.2%", "1.53 µs"],
                           ["Mini-DeepLOB, pruned + int8", "Fewer units per layer, then 8-bit weights", "< 8,414", "66.5%", "–", "0.58 µs"]],
      col_w=[3.0, 4.43, 1.2, 1.1, 1.3, 1.3], size=12, h_row=0.3, bold_rows=(7,))
picture(s, POSTER / "pareto.png", 1.3, 4.35, w=10.7)
footnote(s, "Test day Dec 12; untouched days Dec 16-18 2025 + Jun 12 2026. Mean of 3 seeds. Time: one forecast, one CPU core.", y=6.95)

# ============================================================================================ 11 trading
s = new_slide("Does the speed make money?", "Replayed market making on held-out days, each model acting after its own delay", "Trading")
picture(s, FIG / "race.gif", 0.5, 1.4, w=6.1, caption="Zoom: two minutes of QQQ (live demo in demo/trading.html)")
picture(s, FIG / "pnl4day.png", 6.75, 1.35, w=6.1)
text(s, 0.5, 5.05, 6.1, 1.6, ["Always quoting loses money (−$35.6k): adverse selection",
                              "With a model, quoting only at spreads ≥ 2 ticks: every model profits",
                              "The fast students beat DeepLOB (+$19.7-22.8k vs +$12.8k); most of it on the busy Jun 12"], size=13, bullet=True)
footnote(s, "Fills from real displayed trades, front of the queue, 100-share lot, 1 s mark-out. Students beat random side (95% CI); vs DeepLOB within the noise of 4 days.", y=6.9)

# ============================================================================================ 12 small model limits
s = new_slide("A 60k-weight model leaves little to tune", "The teacher is small and data is plentiful, so there is little left for fancier methods to add", "Distillation")
picture(s, POSTER / "distill_methods.png", 0.5, 1.4, w=7.4)
text(s, 8.25, 1.5, 4.6, 3.0, ["DeepLOB has only 61k weights: little capacity to compress or distil away",
                              "Every method lands within ~0.3 points; most within noise",
                              "Distillation works by removing label noise, not by 'dark knowledge'"], size=14, bullet=True)
box(s, 8.25, 4.0, 4.6, 1.0, PANEL)
text(s, 8.45, 4.12, 4.2, 0.8, [[("So: ", {"bold": True, "color": NAVY}),
                                ("try it on a much bigger model, a live trading ensemble.", {})]], size=15)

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
                              "35% of moves come within 1 ms, so speed matters: students earn more than DeepLOB in the replay",
                              "A small teacher with plenty of data leaves little for fancier distillation"], size=13, bullet=True)
header_bar(s, 4.72, 1.5, 3.9, "Kalshi BTC ensemble")
text(s, 4.72, 1.95, 3.9, 3.0, ["One 9M transformer keeps ~99% of a 36.6M-weight ensemble's forecast quality",
                               "But it trades worse: small forecast gaps matter in a competitive market",
                               "The signal fades slowly, so accuracy beats the student's 0.7 ms"], size=13, bullet=True)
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
