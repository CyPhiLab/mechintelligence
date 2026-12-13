"""Compact concept figure around the photo-real Spirob render.

usage: python layout_real.py RENDER.png OUT.svg
RENDER.json (written by blend_real.py) gives where the segments, bar and hub land in the image.
The teal glow behind the body is a PLACEHOLDER for the information each link holds.
"""
import sys, json, math, base64, io
import numpy as np
from PIL import Image
from drawing import *

src, out = sys.argv[1], sys.argv[2]
meta = json.load(open(src.rsplit(".", 1)[0] + ".json"))
im = Image.open(src).convert("RGBA")
a = np.asarray(im)[..., 3]
ys, xs = np.nonzero(a > 6)
pad = 6
x0, x1, y0, y1 = max(xs.min() - pad, 0), xs.max() + pad, max(ys.min() - pad, 0), ys.max() + pad
im = im.crop((x0, y0, x1, y1))
buf = io.BytesIO(); im.save(buf, "PNG"); img = base64.b64encode(buf.getvalue()).decode()

W, H = 1600, 700
RW = 1010                                   # rendered strip width on the canvas
s = RW / im.width; RH = im.height * s
RX, RY = 110, 60


def P(p):                                   # image pixel -> canvas
    return RX + (p[0] - x0) * s, RY + (p[1] - y0) * s


segs = [P(p) for p in meta["segments"]]
bar, hub = P(meta["bar"]), P(meta["hub"])
first = meta["first_contact"]


def info(i):                                # placeholder: 1 from the first contact on, fading toward the base
    return 1.0 if i >= first else math.exp(-(first - i) / 5.5)


b = ['<defs><filter id="glow" x="-20%" y="-50%" width="140%" height="200%">'
     '<feGaussianBlur stdDeviation="13"/></filter></defs>']
# information glow, drawn behind the robot
g = ['<g filter="url(#glow)">']
for i in range(len(segs) - 1):
    (ax, ay), (bx, by) = segs[i], segs[i + 1]
    w = 120 * (1.0 - 0.6 * i / len(segs))     # canvas units, wider near the base like the body
    g.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="#18a7b8" '
             f'stroke-opacity="{0.6 * info(i) ** 1.5:.2f}" stroke-width="{w:.1f}" stroke-linecap="round"/>')
g.append("</g>")
b += g
b.append(f'<image x="{RX}" y="{RY}" width="{RW}" height="{RH:.1f}" href="data:image/png;base64,{img}"/>')

# world: arrows into the wrap
bx, by = bar
b.append(curve(f"M{bx-120},{by-190} Q{bx-60},{by-170} {bx-25},{by-100}", LIME, 7, "lime"))
b.append(curve(f"M{bx-150},{by+60} Q{bx-110},{by+10} {bx-70},{by+5}", LIME, 7, "lime"))
b.append(text(RX, 40, "WORLD", 16, "#6f8226", weight=700))
b.append(text(RX + 70, 40, "object shape, contact force, terrain, payload", 15, "#6f8226"))

# body label above the arm
mid = segs[6]
b.append(text(mid[0] - 40, mid[1] - 95, "BODY", 16, TEAL, weight=700))
b.append(text(mid[0] + 18, mid[1] - 95, "glow: how much each link holds about the object", 15, TEAL))

# controller beside the hub
cx0, cy0, cw, ch = 1150, 40, 410, 450
b.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" rx="24" fill="{ORANGE}" fill-opacity="0.08" stroke="{ORANGE}" stroke-width="2.5"/>')
b.append(text(cx0 + cw / 2, cy0 + 36, "CONTROLLER", 16, "#c0663a", "middle", 700))
b.append(network(cx0 + cw / 2, cy0 + 130, 230, 130, active=lambda l, j: (l + j) % 3 != 0))
px, py, bw = cx0 + 30, cy0 + 245, cw - 60
b.append(text(px, py, "Who predicts the next move?", 16, INK, weight=600))
b.append(f'<rect x="{px}" y="{py+14}" width="{bw*0.6:.0f}" height="28" rx="6" fill="{TEAL}"/>')
b.append(f'<rect x="{px+bw*0.6:.0f}" y="{py+14}" width="{bw*0.4:.0f}" height="28" rx="6" fill="{ORANGE}"/>')
b.append(text(px + 10, py + 33, "body", 14, "#ffffff", weight=600))
b.append(text(px + bw - 10, py + 33, "controller", 14, "#ffffff", "end", 600))
b.append(text(px, py + 66, "I(S&#8345;&#8330;&#8321; ; S&#8345; | A&#8345;)", 14, TEAL, italic=True))
b.append(text(px + bw, py + 66, "I(S&#8345;&#8330;&#8321; ; A&#8345; | S&#8345;)", 14, "#c0663a", "end", italic=True))
b.append(text(px, py + 96, "Both can be high when body and controller", 13, "#55636b"))
b.append(text(px, py + 114, "work together.", 13, "#55636b"))

# information to the controller and action back to the motors
hx, hy = hub
b.append(curve(f"M{hx+10},{hy-70} C{hx+30},{cy0+40} {cx0-60},{cy0+60} {cx0-8},{cy0+90}", TEAL, 7, "teal"))
b.append(text(hx - 90, cy0 + 12, "what the controller can use", 15, TEAL, weight=600))
b.append(text(hx - 90, cy0 + 32, "I(X ; A)", 15, TEAL, italic=True))
b.append(curve(f"M{cx0-8},{cy0+ch-80} C{cx0-70},{cy0+ch-40} {hx+60},{hy+150} {hx+15},{hy+75}", ORANGE, 7, "orange", dash="2 13"))
b.append(text(cx0 - 20, cy0 + ch + 12, "action: tendon commands", 15, "#c0663a", "end", 600))
b.append(text(RX, 62, "what the body captures:", 15, "#6f8226", weight=600))
b.append(text(RX + 182, 62, "I(W ; X)", 15, "#6f8226", italic=True))


def badge(p, n, c):
    return f'<circle cx="{p[0]:.0f}" cy="{p[1]:.0f}" r="17" fill="{c}"/>' + text(p[0], p[1] + 6, str(n), 18, "#ffffff", "middle", 700)


b.append(badge((bx - 175, by - 175), 1, GREEN))
b.append(badge((mid[0] - 68, mid[1] - 101), 2, BLUE))
b.append(badge((cx0 + cw, cy0), 3, ORANGE))

y = 560
b.append(pill(40, y, 1, "How much does the body capture?", "information at the contact", GREEN, 490))
b.append(pill(555, y, 2, "Where does it go?", "how it spreads and fades inside", BLUE, 490))
b.append(pill(1070, y, 3, "What does it save the controller?", "computation the body takes over", ORANGE, 490))

open(out, "w").write(svg(W, H, "\n".join(b)))
print("render strip height", RH)
