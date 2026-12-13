"""Photo-real render of a simulated Spirob grasp (Blender, Cycles).

usage: bvenv/bin/python blend_real.py GRASP.npz OUT.png [samples] [info]
info = 'none' renders the plain robot (the default for the figure); 'glow' adds a teal glow whose strength follows a
per-link value (PLACEHOLDER values until the real ones are computed).
Environment: RES (long side in px), ASPECT (width / height).
"""
import sys, os, math
import numpy as np
import bpy
from mathutils import Vector, Matrix

npz, out = sys.argv[1], sys.argv[2]
samples = int(sys.argv[3]) if len(sys.argv) > 3 else 128
mode = sys.argv[4] if len(sys.argv) > 4 else 'none'
RES = int(os.environ.get('RES', 1600)); ASPECT = float(os.environ.get('ASPECT', 1.6))
Z = np.load(npz)
n = int(Z['n'][0])
touching = set(int(t) for t in Z['touching'])            # body ids (segment index + 1)

bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
scn.render.engine = 'CYCLES'; scn.cycles.device = 'CPU'
scn.cycles.samples = samples; scn.cycles.use_denoising = True
scn.render.film_transparent = True
scn.render.resolution_x = RES; scn.render.resolution_y = int(RES / ASPECT)
scn.view_settings.view_transform = 'AgX'; scn.view_settings.look = 'AgX - Base Contrast'

world = bpy.data.worlds.new('w'); scn.world = world; world.use_nodes = True
bg = world.node_tree.nodes['Background']
bg.inputs[0].default_value = (0.92, 0.93, 0.95, 1); bg.inputs[1].default_value = 0.18


def principled(name, color, rough, **kw):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Roughness'].default_value = rough
    for k, v in kw.items():
        b.inputs[k].default_value = v
    return m, b


def printed_plastic(name, glow=0.0):
    """Matte white print with faint layer lines along the segment axis (object x)."""
    m, b = principled(name, (0.86, 0.86, 0.84), 0.62, **{'Subsurface Weight': 0.12,
                                                        'Subsurface Radius': (0.003, 0.003, 0.003)})
    nt = m.node_tree
    tc = nt.nodes.new('ShaderNodeTexCoord')
    wave = nt.nodes.new('ShaderNodeTexWave'); wave.wave_type = 'BANDS'; wave.bands_direction = 'X'
    wave.inputs['Scale'].default_value = 900.0; wave.inputs['Distortion'].default_value = 0.4
    noise = nt.nodes.new('ShaderNodeTexNoise'); noise.inputs['Scale'].default_value = 400.0
    mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'FLOAT'; mix.inputs['Factor'].default_value = 0.3
    bump = nt.nodes.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = 0.12
    bump.inputs['Distance'].default_value = 0.0004
    nt.links.new(tc.outputs['Object'], wave.inputs['Vector'])
    nt.links.new(tc.outputs['Object'], noise.inputs['Vector'])
    nt.links.new(wave.outputs['Fac'], mix.inputs['A'])
    nt.links.new(noise.outputs['Fac'], mix.inputs['B'])
    nt.links.new(mix.outputs['Result'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], b.inputs['Normal'])
    if glow > 0:
        b.inputs['Emission Color'].default_value = (0.05, 0.62, 0.72, 1)
        b.inputs['Emission Strength'].default_value = glow
        b.inputs['Subsurface Weight'].default_value = 0.35
    return m


strap_mat, sb = principled('strap', (0.012, 0.012, 0.013), 1.0, **{'Sheen Weight': 0.3,
                                                                   'Sheen Roughness': 0.4})
tendon_mat, _ = principled('tendon', (0.9, 0.9, 0.88), 0.7)
hub_mat, _ = principled('hub', (0.025, 0.025, 0.027), 0.45)
panel_mat, _ = principled('panel', (0.88, 0.89, 0.9), 0.55)
_nt = strap_mat.node_tree
_tc = _nt.nodes.new('ShaderNodeTexCoord')
_nz = _nt.nodes.new('ShaderNodeTexNoise'); _nz.inputs['Scale'].default_value = 900.0
_nz.inputs['Detail'].default_value = 6.0
_bp = _nt.nodes.new('ShaderNodeBump'); _bp.inputs['Strength'].default_value = 0.8
_bp.inputs['Distance'].default_value = 0.0005
_nt.links.new(_tc.outputs['Object'], _nz.inputs['Vector'])
_nt.links.new(_nz.outputs['Fac'], _bp.inputs['Height'])
_nt.links.new(_bp.outputs['Normal'], sb.inputs['Normal'])
bar_mat, _ = principled('bar', (0.58, 0.59, 0.6), 0.32, **{'Metallic': 1.0})

# placeholder information value per link: 1 from the first contact on, decaying toward the base
first = min(touching) - 1 if touching else n - 1


def info(i):
    return 1.0 if i >= first else math.exp(-(first - i) / 5.5)


def chain_axis(i):
    R = Z[f'R{i}']
    j = min(i + 1, n - 1); k = max(j - 1, 0)
    dvec = Z[f'p{j}'] - Z[f'p{k}']
    return int(np.argmax(np.abs(R.T @ dvec)))


def link(obj):
    scn.collection.objects.link(obj); return obj


for i in range(n):
    R, p = Z[f'R{i}'], Z[f'p{i}']
    vloc = (Z[f'v{i}'] - p) @ R                       # vertices in the body frame
    faces = [tuple(int(k) for k in t) for t in Z[f'f{i}']]
    M = Matrix([[R[0, 0], R[0, 1], R[0, 2], p[0]], [R[1, 0], R[1, 1], R[1, 2], p[1]],
                [R[2, 0], R[2, 1], R[2, 2], p[2]], [0, 0, 0, 1]])
    me = bpy.data.meshes.new(f'seg{i}'); me.from_pydata([tuple(v) for v in vloc], [], faces); me.update()
    ob = link(bpy.data.objects.new(f'seg{i}', me)); ob.matrix_world = M
    g = 0.0 if mode == 'none' else 0.9 * info(i) ** 2
    ob.data.materials.append(printed_plastic(f'pl{i}', g))
    bv = ob.modifiers.new('bevel', 'BEVEL'); bv.width = 0.0007; bv.segments = 2; bv.limit_method = 'ANGLE'

    a = chain_axis(i)
    lo, hi = vloc.min(0), vloc.max(0); c = (lo + hi) / 2; L = hi[a] - lo[a]
    if i < 17:                                     # fabric strap around the middle of the segment
        sv = vloc.copy()
        for ax in range(3):
            if ax != a:
                sv[:, ax] = c[ax] + (sv[:, ax] - c[ax]) * 1.09
        sm = bpy.data.meshes.new(f'strap{i}'); sm.from_pydata([tuple(v) for v in sv], [], faces); sm.update()
        so = link(bpy.data.objects.new(f'strap{i}', sm)); so.matrix_world = M
        so.data.materials.append(strap_mat)
        size = [abs(hi[k] - lo[k]) * 3 for k in range(3)]; size[a] = 0.44 * L
        bpy.ops.mesh.primitive_cube_add(size=1)
        cut = bpy.context.active_object; cut.scale = size
        # tilt the band about the cross axis that faces the camera (world x), as the straps on
        # the lab robot wrap diagonally
        cross = [ax for ax in range(3) if ax != a]
        tilt_ax = max(cross, key=lambda ax: abs(R[0, ax]))
        axis = [0.0, 0.0, 0.0]; axis[tilt_ax] = 1.0
        tilt = Matrix.Rotation(math.radians(18), 4, Vector(axis))
        cl = Vector(c); cut.matrix_world = M @ Matrix.Translation(cl) @ tilt @ Matrix.Diagonal((*size, 1.0))
        mod = so.modifiers.new('cut', 'BOOLEAN'); mod.operation = 'INTERSECT'; mod.object = cut
        mod.solver = 'EXACT'
        bpy.context.view_layer.objects.active = so
        bpy.ops.object.modifier_apply(modifier='cut')
        bpy.data.objects.remove(cut, do_unlink=True)

# tendons
for t in range(3):
    pts = Z[f'ten{t}']
    pts = pts[pts[:, 1] > -0.005]                 # stop at the hub
    cu = bpy.data.curves.new(f'ten{t}', 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = 0.0006; cu.bevel_resolution = 3
    sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for j, q in enumerate(pts):
        sp.points[j].co = (*q, 1)
    co = link(bpy.data.objects.new(f'ten{t}', cu)); co.data.materials.append(tendon_mat)

# base: black spool hub on a white panel (the chain runs along +y from y = 0)
z0 = float(Z['p0'][2])
bpy.ops.mesh.primitive_cylinder_add(radius=0.048, depth=0.07, location=(0, -0.035, z0), rotation=(math.pi / 2, 0, 0), vertices=96)
hub = bpy.context.active_object; hub.data.materials.append(hub_mat)
b = hub.modifiers.new('bevel', 'BEVEL'); b.width = 0.004; b.segments = 4
bpy.ops.object.shade_smooth()
bpy.ops.mesh.primitive_cube_add(location=(0, -0.078, z0), scale=(0.07, 0.008, 0.07))
panel = bpy.context.active_object; panel.data.materials.append(panel_mat)
b = panel.modifiers.new('bevel', 'BEVEL'); b.width = 0.003; b.segments = 3

# the bar being grasped (axis along x), shortened so the wrap is visible
bx, by, bz, br, bh = Z['bar']
bpy.ops.mesh.primitive_cylinder_add(radius=br * 0.995, depth=0.26, location=(bx + 0.115, by, bz), rotation=(0, math.pi / 2, 0), vertices=128)
bar = bpy.context.active_object; bar.data.materials.append(bar_mat)
b = bar.modifiers.new('bevel', 'BEVEL'); b.width = 0.002; b.segments = 3
bpy.ops.object.shade_smooth()

# lights: big soft key from the upper front, rim from behind, low fill
def area(name, energy, size, loc, target, color=(1, 1, 1)):
    L = bpy.data.lights.new(name, 'AREA'); L.energy = energy; L.size = size; L.color = color
    o = link(bpy.data.objects.new(name, L)); o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()


centre = (0.0, 0.17, z0 - 0.01)
area('key', 30, 0.35, (-0.55, 0.35, 0.8), centre)
area('rim', 30, 0.3, (0.6, -0.1, 0.5), centre, (0.9, 0.95, 1.0))
area('fill', 4, 1.2, (-0.5, 0.4, -0.3), centre)

# camera: from the -x side, looking along the bar, slightly above and turned
cam = bpy.data.cameras.new('cam'); cam.lens = 135
co = link(bpy.data.objects.new('cam', cam)); scn.camera = co
co.location = Vector(centre) + Vector((-1.78, 0.07, 0.57))
co.rotation_euler = (Vector(centre) - co.location).to_track_quat('-Z', 'Y').to_euler()
cam.shift_x = 0.0
cam.dof.use_dof = True; cam.dof.focus_distance = (Vector(centre) - co.location).length; cam.dof.aperture_fstop = 8

# where things land in the image, for the 2D overlay (glow, arrows, labels)
import json
from bpy_extras.object_utils import world_to_camera_view
bpy.context.view_layer.update()
def px(v):
    c = world_to_camera_view(scn, co, Vector(v))
    return [c.x * scn.render.resolution_x, (1 - c.y) * scn.render.resolution_y]
proj = {'segments': [px(Z[f'v{i}'].mean(0)) for i in range(n)],
        'bar': px(Z['bar'][:3]), 'hub': px((0, -0.035, z0)), 'first_contact': first,
        'size': [scn.render.resolution_x, scn.render.resolution_y]}
json.dump(proj, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1)
scn.render.filepath = out
bpy.ops.render.render(write_still=True)
print('wrote', out)
