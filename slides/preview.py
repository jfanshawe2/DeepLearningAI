"""Approximate visual preview of a .pptx (python-pptx shapes -> absolutely positioned HTML -> Chrome screenshots).

Used for layout QA when PowerPoint / LibreOffice rendering is not available: same positions, sizes, Calibri text,
fills, pictures and tables. Text wrapping is close to PowerPoint's but not identical.

    python slides/preview.py slides/DistillationLearning_HFT.pptx  -> slides/preview/slide-NN.png
"""
import base64
import html
import mimetypes
import subprocess
import sys
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

PX = 96 / 914400          # EMU -> px


def color(c, default="#000"):
    try:
        if c is not None and c.type is not None and c.rgb is not None:
            return "#" + str(c.rgb)
    except Exception:
        pass
    return default


def runs_html(tf):
    out = []
    for p in tf.paragraphs:
        bullet = p._p.pPr is not None and p._p.pPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar") is not None
        align = {1: "left", 2: "center", 3: "right"}.get(int(p.alignment) if p.alignment else 1, "left")
        sa = p.space_after.pt if p.space_after is not None else 0
        spans = []
        for r in p.runs:
            f = r.font
            st = f"font-size:{f.size.pt if f.size else 18}pt;color:{color(f.color)};font-weight:{'700' if f.bold else '400'};" \
                 f"font-style:{'italic' if f.italic else 'normal'}"
            spans.append(f'<span style="{st}">{html.escape(r.text)}</span>')
        pre = '<span style="display:inline-block;width:0.2in;margin-left:-0.2in">•</span>' if bullet else ""
        pad = "padding-left:0.22in;" if bullet else ""
        out.append(f'<div style="text-align:{align};margin:0 0 {sa}pt 0;{pad}line-height:1.12">{pre}{"".join(spans) or "&nbsp;"}</div>')
    return "".join(out)


def slide_html(slide, W, H):
    parts = []
    for sh in slide.shapes:
        x, y, w, h = sh.left * PX, sh.top * PX, sh.width * PX, sh.height * PX
        base = f"position:absolute;left:{x:.1f}px;top:{y:.1f}px;width:{w:.1f}px;height:{h:.1f}px;"
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
            blob = sh.image.blob
            mime = sh.image.content_type
            parts.append(f'<img style="{base}object-fit:fill" src="data:{mime};base64,{base64.b64encode(blob).decode()}">')
            continue
        if sh.has_table if hasattr(sh, "has_table") else False:
            t = sh.table
            rows = []
            for i, row in enumerate(t.rows):
                cells = []
                for j, c in enumerate(row.cells):
                    bg = color(c.fill.fore_color, "#fff") if c.fill.type == 1 else "#fff"
                    cw = t.columns[j].width * PX
                    cells.append(f'<td style="background:{bg};width:{cw:.0f}px;padding:2px 6px;border:0">{runs_html(c.text_frame)}</td>')
                rows.append(f'<tr style="height:{row.height * PX:.0f}px">{"".join(cells)}</tr>')
            parts.append(f'<table style="{base}height:auto;border-collapse:collapse">{"".join(rows)}</table>')
            continue
        fill = ""
        try:
            if sh.fill.type == 1:
                fill = f"background:{color(sh.fill.fore_color, 'transparent')};"
        except Exception:
            pass
        try:
            ast = str(sh.auto_shape_type)
        except Exception:
            ast = ""
        radius = "border-radius:10px;" if "ROUNDED" in ast else ""
        if "RIGHT_ARROW" in ast:
            fill = ""
            parts.append(f'<div style="{base}color:#8C8C8C;font-size:{h * 0.9:.0f}px;line-height:{h:.0f}px;text-align:center">➜</div>')
            continue
        txt = ""
        if sh.has_text_frame and sh.text_frame.text.strip():
            anchor = {1: "flex-start", 3: "center", 4: "flex-end"}.get(int(sh.text_frame.vertical_anchor) if sh.text_frame.vertical_anchor else 1, "flex-start")
            txt = f'<div style="display:flex;flex-direction:column;justify-content:{anchor};height:100%">{runs_html(sh.text_frame)}</div>'
        parts.append(f'<div style="{base}{fill}{radius}overflow:visible">{txt}</div>')
    return f'<div style="position:relative;width:{W}px;height:{H}px;background:#fff;overflow:hidden;font-family:Calibri,Carlito,Arial">{"".join(parts)}</div>'


def main(path, out_dir=None):
    prs = Presentation(path)
    W, H = round(prs.slide_width * PX), round(prs.slide_height * PX)
    out = Path(out_dir or Path(path).resolve().parent / "preview").resolve()
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("slide-*.png"):
        f.unlink()
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    for i, s in enumerate(prs.slides, 1):
        page = out / f"slide-{i:02d}.html"
        page.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>body{{margin:0}}</style></head><body>{slide_html(s, W, H)}</body></html>')
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={W},{H}", "--force-device-scale-factor=1.5",
                        f"--screenshot={out / f'slide-{i:02d}.png'}", page.as_uri()], capture_output=True)
        page.unlink()
    print("wrote", len(prs.slides), "previews to", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
