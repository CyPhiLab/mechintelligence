"""Drawing helpers for the concept figure: colours, text, arrows, the network glyph."""
import math

TEAL = "#1f8a99"      # information (matches the existing art)
LIME = "#a9c23a"      # environmental interaction (matches the existing art)
GREEN = "#5cb85c"     # task 1 colour in the proposals
BLUE = "#4aa3d8"      # task 2
ORANGE = "#ef9b6b"    # task 3
INK = "#26323a"
GREY = "#9aa5ab"
FONT = "Inter, Helvetica, Arial, sans-serif"


def text(x, y, s, size=18, color=INK, anchor="start", weight=400, italic=False):
    st = ' font-style="italic"' if italic else ""
    return (f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}"{st}>{s}</text>')


def network(x, y, w, h, color=INK, node=TEAL, active=None):
    """A small feed-forward network glyph centred at (x, y)."""
    layers = [3, 5, 5, 2]
    pos = []
    for li, n in enumerate(layers):
        lx = x - w / 2 + li * w / (len(layers) - 1)
        col = []
        for j in range(n):
            ly = y - h / 2 + (j + 0.5) * h / n
            col.append((lx, ly))
        pos.append(col)
    s = []
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                s.append(f'<line x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" stroke="{GREY}" stroke-width="0.8" stroke-opacity="0.6"/>')
    for li, col in enumerate(pos):
        for j, p in enumerate(col):
            on = active(li, j) if active else True
            s.append(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="6.5" fill="{node if on else "#ffffff"}" stroke="{color}" stroke-width="1.4"/>')
    return "\n".join(s)


def arrow_defs():
    out = ["<defs>"]
    for name, c in [("teal", TEAL), ("lime", LIME), ("orange", ORANGE), ("ink", INK), ("grey", GREY),
                    ("green", GREEN), ("blue", BLUE)]:
        out.append(
            f'<marker id="ah-{name}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
    out.append("</defs>")
    return "\n".join(out)


def curve(d, color, width=5, name=None, dash=None, opacity=1.0):
    m = f' marker-end="url(#ah-{name})"' if name else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-opacity="{opacity}"{da}{m}/>'


def pill(x, y, num, title, sub, color, w=380):
    s = [f'<rect x="{x}" y="{y}" width="{w}" height="78" rx="16" fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-width="2.5"/>',
         f'<circle cx="{x+34}" cy="{y+39}" r="19" fill="{color}"/>',
         text(x + 34, y + 46, str(num), 20, "#ffffff", "middle", 700),
         text(x + 66, y + 34, title, 19, INK, weight=600),
         text(x + 66, y + 60, sub, 15, "#55636b")]
    return "\n".join(s)


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>{arrow_defs()}{body}</svg>')
