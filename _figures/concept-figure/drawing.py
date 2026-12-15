"""Drawing helpers for the concept figure: colours, text, arrows, the network glyph.

All sizes are in points (1/72 inch). The figure's canvas is 468 pt wide, the text width of a
page with 1-inch margins, so a font size here is the size it prints at.
"""
import re

TEAL = "#1f8a99"      # information (matches the existing art)
TEAL_TEXT = "#16707d"
LIME = "#a9c23a"      # environmental interaction (matches the existing art)
LIME_TEXT = "#5f7320"
GREEN = "#5cb85c"     # task 1 colour in the proposals
BLUE = "#4aa3d8"      # task 2
ORANGE = "#ef9b6b"    # task 3
ORANGE_TEXT = "#b45a2e"
INK = "#26323a"
GREY = "#9aa5ab"
FONT = "Helvetica, Arial, sans-serif"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rich(s, size):
    """Text with subscripts written as S_{n+1}; returns tspans that shift down and back up."""
    out, sub = [], size * 0.72
    for part in re.split(r"(_\{[^}]*\})", s):
        if part.startswith("_{"):
            out.append(f'<tspan dy="{size*0.25:.2f}" font-size="{sub:.1f}">{esc(part[2:-1])}</tspan>'
                       f'<tspan dy="{-size*0.25:.2f}"> </tspan>')
        elif part:
            out.append(esc(part))
    return "".join(out)


def text(x, y, s, size=8, color=INK, anchor="start", weight=400, italic=False, tid=None):
    st = ' font-style="italic"' if italic else ""
    i = f' id="{tid}"' if tid else ""
    return (f'<text{i} x="{x:.2f}" y="{y:.2f}" font-family="{FONT}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}"{st}>{rich(s, size)}</text>')


def network(x, y, w, h, color=INK, node=TEAL, active=None, r=2.4):
    """A small feed-forward network glyph centred at (x, y)."""
    layers = [3, 5, 5, 2]
    pos = []
    for li, n in enumerate(layers):
        lx = x - w / 2 + li * w / (len(layers) - 1)
        pos.append([(lx, y - h / 2 + (j + 0.5) * h / n) for j in range(n)])
    s = []
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                s.append(f'<line x1="{p[0]:.2f}" y1="{p[1]:.2f}" x2="{q[0]:.2f}" y2="{q[1]:.2f}" '
                         f'stroke="{GREY}" stroke-width="0.35" stroke-opacity="0.7"/>')
    for li, col in enumerate(pos):
        for j, p in enumerate(col):
            on = active(li, j) if active else True
            s.append(f'<circle cx="{p[0]:.2f}" cy="{p[1]:.2f}" r="{r}" fill="{node if on else "#ffffff"}" '
                     f'stroke="{color}" stroke-width="0.6"/>')
    return "\n".join(s)


def arrow_defs():
    out = ["<defs>"]
    for name, c in [("teal", TEAL), ("lime", LIME), ("orange", ORANGE), ("ink", INK)]:
        out.append(
            f'<marker id="ah-{name}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="3.6" markerHeight="3.6" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
    out.append("</defs>")
    return "\n".join(out)


def curve(d, color, width=2.0, name=None, dash=None, pid=None):
    m = f' marker-end="url(#ah-{name})"' if name else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    i = f' id="{pid}"' if pid else ""
    return (f'<path{i} d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="round"{da}{m}/>')


def badge(x, y, n, color, r=6.5):
    return (f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>'
            + text(x, y + 3.1, str(n), 8.5, "#ffffff", "middle", 700))


def pill(x, y, w, h, num, lines, color):
    s = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{color}" fill-opacity="0.14" '
         f'stroke="{color}" stroke-width="1"/>',
         badge(x + 13, y + h / 2, num, color, 7)]
    top = y + h / 2 - (len(lines) - 1) * 5.4 + 3.1
    for k, line in enumerate(lines):
        s.append(text(x + 25, top + k * 10.8, line, 9, INK, weight=700))
    return "\n".join(s)


def layer(name, body):
    """A named group; Inkscape shows it as a layer, Illustrator as a named group."""
    return (f'<g id="{name}" inkscape:groupmode="layer" inkscape:label="{name}">\n{body}\n</g>')


def svg(w, h, body, width_in):
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
            f'width="{width_in}in" height="{width_in * h / w:.3f}in" viewBox="0 0 {w} {h:.1f}">\n'
            f'{arrow_defs()}\n{body}\n</svg>\n')
