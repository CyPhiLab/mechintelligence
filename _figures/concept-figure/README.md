# Concept figure for proposals

This folder makes the high-level figure for proposals, the website and talks. The figure
shows the Spirob grasping a bar. On the left is the world, in the middle the body, and on
the right the controller, with the three questions the research asks along the bottom:

1. How much does the body capture? (information at the contact)
2. Where does it go? (how it spreads through the body and fades)
3. What does it save the controller? (computation the body takes over)

The folder starts with an underscore so that Quarto leaves it out of the book.

**Status: draft.** The robot's pose is simulated, but two things are placeholders. The teal
glow behind the body falls off exponentially from the first link that touches the bar. It is
not yet a computed measure of what each link holds. The body/controller split in the
controller box (60/40) is also made up.

## How the figure is made

There are three steps. Each writes into `out/`.

**1. Simulate the grasp** (`sim_grasp.py`, `sim_export.py`). This step uses the robot model
and fitted drive model from
[CyPhiLab/spirob_mujoco](https://github.com/CyPhiLab/spirob_mujoco). The scene is that
repository's `cylinder.xml` with two changes: the floor no longer collides, so the arm hangs
in the air as on the lab rig, and a fixed horizontal bar is added. Over six simulated seconds
the two lower tendons are pulled together, ramping to −0.9 A, and the arm curls down around
the bar. With the bar at y = 0.34 m, z = 0.06 m, segments 12 to 25 end up touching it. The
script saves each segment's mesh in world coordinates, the body frames, the tendon paths and
the bar to `out/grasp.npz`, plus a plain MuJoCo side view.

**2. Render** (`blend_real.py`). Blender (Cycles) builds the scene from `grasp.npz`. The
materials follow the lab robot: matte white printed plastic with faint layer lines, black
fabric straps on segments 1 to 17, white tendon strings, a black spool hub on a white panel,
and a brushed metal bar. The background is transparent. The script also writes a `.json` file
that gives the pixel position of every segment, the bar and the hub, so the overlay in step 3
lines up with the render.

**3. Lay out** (`layout.py`, `drawing.py`, `export.js`). This step crops the render,
draws the information glow behind the body, and adds the arrows, the controller box and the
three questions as an SVG. `export.js` then writes a PNG at 300 dpi and a PDF.

## Page size and editing

The figure is drawn at its printed size: 6.5 inches (468 points) wide, which is the text width
of a letter page with 1-inch margins. All sizes in `layout.py` and `drawing.py` are in points,
so a label set at 8 pt prints at 8 pt. Labels are 8 pt and headings 9 pt. Keep new text at
8 pt or larger so it stays readable on the page.

`out/concept.svg` is the file to edit, in Inkscape or Illustrator. The text is live, and the
arrows, boxes and network are vector shapes. Each part sits in its own named group (Inkscape
shows these as layers): `glow`, `render`, `world`, `body`, `controller`, `signals` and
`questions`. The render and the glow are embedded images. The font is Helvetica, with Arial
as the fallback. `out/concept.pdf` also has live text, but it embeds the font that was on the
machine that made it, so it is better for placing in a document than for editing.

If you edit the SVG by hand, the changes are lost the next time `layout.py` runs. For a lasting
change, edit `layout.py`, or save your edited copy under a new name.

## Running it

You need a checkout of `spirob_mujoco`, Python 3.11 or later with `mujoco`, `numpy` and
`pillow`, Blender's Python module (`bpy`, which needs Python 3.11), and Node with Playwright
for the PNG and PDF export. On a machine without a display, MuJoCo needs `MUJOCO_GL=egl`.

```bash
uv venv -p 3.11 .venv-fig && uv pip install -p .venv-fig/bin/python mujoco numpy pillow bpy
```

```bash
export SPIROB_MUJOCO=/path/to/spirob_mujoco
```

```bash
MUJOCO_GL=egl .venv-fig/bin/python sim_export.py '{"bar_y":0.34,"bar_z":0.06}' out/grasp
```

```bash
RES=2400 ASPECT=1.6 .venv-fig/bin/python blend_real.py out/grasp.npz "$PWD/out/render.png" 96
```

```bash
.venv-fig/bin/python layout.py out/render.png out/concept.svg && node export.js out/concept.svg
```

A test render at `RES=800` with 8 samples takes about 15 seconds on four CPU cores. The full
render at `RES=2400` with 96 samples takes several minutes. Set `DPI=600` before
`node export.js` for a sharper PNG.

## Settings worth changing

- Grasp: `bar_y`, `bar_z` and `bar_r` place and size the bar; `cur` is the final tendon current
  in amperes (pulling is negative); `T` is the simulated time in seconds.
- Camera and lights: near the end of `blend_real.py`.
- Glow: `info()` in `layout.py` (and in `blend_real.py` for the `glow` mode, which colours the
  plastic itself). Replace it with computed per-link values when they exist.
