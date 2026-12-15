"""Concept figure around the photo-real Spirob render, sized for a printed page.

usage: python layout.py RENDER.png OUT.svg

The canvas is 468 pt (6.5 in) wide, the text width of a letter page with 1-inch margins,
and all sizes are in points, so 8 pt text here prints at 8 pt. Each part of the figure sits in
its own named layer (render, glow, world, body, controller, signals, questions) so it can be
edited in Inkscape or Illustrator. The render and the glow are embedded images; everything else
is live text and vector shapes.

RENDER.json (written by blend_real.py) gives where the segments, bar and hub land in the image.
The teal glow behind the body is a PLACEHOLDER for the information each link holds, and the
60/40 split in the controller box is a PLACEHOLDER too.
"""
import sys, json, math, base64, io
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from drawing import *

src, out = sys.argv[1], sys.argv[2]
meta = json.load(open(src.rsplit(".", 1)[0] + ".json"))
im = Image.open(src).convert("RGBA")
a = np.asarray(im)[..., 3]
ys, xs = np.nonzero(a > 6)
pad = 6
x0, x1, y0, y1 = max(xs.min() - pad, 0), xs.max() + pad, max(ys.min() - pad, 0), ys.max() + pad
im = im.crop((x0, y0, x1, y1))


def b64(img):
    buf = io.BytesIO(); img.save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


W = 468                                     # 6.5 in in points
RX, RY, RW = 24, 30, 298                    # where the render strip sits
s = RW / im.width; RH = im.height * s
CX, CW = 334, 132                           # controller box
PY, PH = RY + RH + 22, 34                   # question pills
H = PY + PH + 3


def P(p):                                   # image pixel -> canvas point
    return RX + (p[0] - x0) * s, RY + (p[1] - y0) * s


segs = [P(p) for p in meta["segments"]]
bar, hub = P(meta["bar"]), P(meta["hub"])
first = meta["first_contact"]


def info(i):                                # placeholder: 1 from the first contact on, fading toward the base
    return 1.0 if i >= first else math.exp(-(first - i) / 5.5)


# ---- glow: drawn as a blurred raster so it looks the same in every editor ----
K = 6                                       # pixels per point in the glow image
gx0, gy0, gw, gh = RX - 24, RY - 24, RW + 48, RH + 48
glow = Image.new("RGBA", (int(gw * K), int(gh * K)), (0, 0, 0, 0))
alpha = Image.new("L", glow.size, 0)
d = ImageDraw.Draw(alpha)
for i in range(len(segs) - 1):
    (ax, ay), (bx_, by_) = segs[i], segs[i + 1]
    w = 35 * (1.0 - 0.6 * i / len(segs))  # points, wider near the base like the body
    v = int(255 * 0.6 * info(i) ** 1.5)
    pa = ((ax - gx0) * K, (ay - gy0) * K); pb = ((bx_ - gx0) * K, (by_ - gy0) * K)
    d.line([pa, pb], fill=v, width=int(w * K))
    for c in (pa, pb):                      # round caps
        r = w * K / 2
        d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=v)
alpha = alpha.filter(ImageFilter.GaussianBlur(3.8 * K))
glow.paste((0x18, 0xa7, 0xb8, 255), (0, 0, *glow.size))
glow.putalpha(alpha)
glow = glow.resize((glow.width // 2, glow.height // 2), Image.LANCZOS)

L = {}
L["glow"] = (f'<image x="{gx0}" y="{gy0}" width="{gw}" height="{gh}" '
             f'xlink:href="data:image/png;base64,{b64(glow)}"/>')
L["render"] = (f'<image x="{RX}" y="{RY}" width="{RW}" height="{RH:.2f}" '
               f'xlink:href="data:image/png;base64,{b64(im)}"/>')

# ---- world: what the body touches ----
bx, by = bar
w = [badge(RX - 15, 8, 1, GREEN),
     text(RX - 5, 11, "World", 9, LIME_TEXT, weight=700),
     text(RX + 24, 11, "object shape, contact force, payload", 8, LIME_TEXT),
     text(RX - 5, 21.5, "I(W ; X): what the body captures", 8, LIME_TEXT),
     curve(f"M{bx-38},{by-52} Q{bx-20},{by-48} {bx-9},{by-29}", LIME, 2.2, "lime"),
     curve(f"M{bx-38},{by+22} Q{bx-30},{by+5} {bx-22},{by+2}", LIME, 2.2, "lime")]
L["world"] = "\n".join(w)

# ---- body label above the arm ----
mid = segs[7]
ly = mid[1] - 31
L["body"] = "\n".join([badge(mid[0] - 26, ly - 3, 2, BLUE),
                       text(mid[0] - 16, ly, "Body", 9, TEAL_TEXT, weight=700),
                       text(mid[0] + 9, ly, "glow = information each link holds", 8, TEAL_TEXT)])

# ---- controller ----
cy0, ch = RY - 4, RH + 8
c = [f'<rect x="{CX}" y="{cy0}" width="{CW}" height="{ch:.1f}" rx="7" fill="{ORANGE}" fill-opacity="0.08" '
     f'stroke="{ORANGE}" stroke-width="1"/>',
     badge(CX + 13, cy0 + 11, 3, ORANGE),
     text(CX + 23, cy0 + 14, "Controller", 9, ORANGE_TEXT, weight=700),
     network(CX + CW / 2, cy0 + 37, 76, 27, r=1.9, active=lambda l, j: (l + j) % 3 != 0)]
px, bw = CX + 9, CW - 18
py = cy0 + 64
c += [text(CX + CW / 2, py, "Who predicts the next move?", 8, INK, "middle", 700),
      f'<rect x="{px}" y="{py+5}" width="{bw*0.6:.2f}" height="12" rx="2.5" fill="{TEAL}"/>',
      f'<rect x="{px+bw*0.6:.2f}" y="{py+5}" width="{bw*0.4:.2f}" height="12" rx="2.5" fill="{ORANGE}"/>',
      text(px + 4, py + 14, "body", 8, "#ffffff", weight=700),
      text(px + bw - 4, py + 14, "controller", 8, "#ffffff", "end", 700),
      text(px, py + 28, "I(S_{n+1} ; S_{n} | A_{n})", 8, TEAL_TEXT, italic=True),
      text(px + bw, py + 39, "I(S_{n+1} ; A_{n} | S_{n})", 8, ORANGE_TEXT, "end", italic=True),
      text(px, py + 53, "Both can be high when the body", 8, "#55636b"),
      text(px, py + 63, "and controller work together.", 8, "#55636b")]
L["controller"] = "\n".join(c)

# ---- signals between body and controller ----
hx, hy = hub
sg = [curve(f"M{hx+2},{hy-20} C{hx+4},{cy0+6} {CX-16},{cy0+14} {CX-3},{cy0+24}", TEAL, 2.2, "teal"),
      text(CX - 4, 11, "I(X ; A): what the", 8, TEAL_TEXT, "end"),
      text(CX - 4, 21.5, "controller can use", 8, TEAL_TEXT, "end"),
      curve(f"M{CX-3},{cy0+ch-22} C{CX-18},{cy0+ch-8} {hx+18},{hy+42} {hx+5},{hy+22}", ORANGE, 2.2,
            "orange", dash="0.1 4"),
      text(CX - 4, RY + RH + 9, "action: tendon commands", 8, ORANGE_TEXT, "end")]
L["signals"] = "\n".join(sg)

# ---- the three questions ----
pw = (W - 2 * 6 - 2 * 6) / 3
L["questions"] = "\n".join([
    pill(6, PY, pw, PH, 1, ["How much does the body", "capture at the contact?"], GREEN),
    pill(6 + pw + 6, PY, pw, PH, 2, ["Where does it go", "inside the body?"], BLUE),
    pill(6 + 2 * (pw + 6), PY, pw, PH, 3, ["What does the body", "save the controller?"], ORANGE)])

order = ["glow", "render", "world", "body", "controller", "signals", "questions"]
body = f'<rect id="background" width="{W}" height="{H:.1f}" fill="#ffffff"/>\n'
body += "\n".join(layer(k, L[k]) for k in order)
open(out, "w").write(svg(W, H, body, 6.5))
print(f"canvas {W} x {H:.1f} pt = 6.5 x {H/72:.2f} in; render strip {RW} x {RH:.1f} pt")
