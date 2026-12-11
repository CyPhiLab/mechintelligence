"""Run the simulated grasp, preview it from the side, and export everything Blender needs.

usage: python sim_export.py '{"bar_y":0.34,"bar_z":0.06}' out/grasp
writes out/grasp.npz (segment meshes in world coordinates, body frames, tendon paths, bar)
and out/grasp_side.png (a plain MuJoCo preview). Needs MUJOCO_GL=egl on a headless machine.
"""
import sys, json
import numpy as np
import mujoco
from PIL import Image
from sim_grasp import run


def seg_geoms(m):
    """The visual mesh geoms of the robot's segments, base to tip."""
    return [g for g in range(m.ngeom)
            if m.geom_group[g] == 2 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]


def mesh_world_verts(m, d, g):
    mid = m.geom_dataid[g]
    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    return d.geom_xpos[g] + m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T


args = json.loads(sys.argv[1])
out = sys.argv[2]
m, d, touching = run(**args)
gs = [g for g in seg_geoms(m) if m.geom_bodyid[g] <= 25]
arrs = {'n': np.array([len(gs)]), 'touching': np.array(touching)}
for i, g in enumerate(gs):
    mid = m.geom_dataid[g]
    fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
    arrs[f'v{i}'] = mesh_world_verts(m, d, g)
    arrs[f'f{i}'] = m.mesh_face[fa:fa + fn]
    arrs[f'R{i}'] = d.xmat[m.geom_bodyid[g]].reshape(3, 3)        # body frame, for the straps
    arrs[f'p{i}'] = d.xpos[m.geom_bodyid[g]]
for t in range(m.ntendon):                                        # tendon paths as polylines
    a, n = d.ten_wrapadr[t], d.ten_wrapnum[t]
    pts = d.wrap_xpos.reshape(-1, 3)[a:a + n]
    arrs[f'ten{t}'] = pts[np.linalg.norm(pts, axis=1) > 0]
bar = m.geom('bar').id
arrs['bar'] = np.r_[d.geom_xpos[bar], m.geom_size[bar, :2]]
np.savez(out + '.npz', **arrs)

r = mujoco.Renderer(m, 900, 900)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [0, 0.22, 0.12]; cam.distance = 0.9; cam.elevation = 0; cam.azimuth = 0
opt = mujoco.MjvOption(); opt.geomgroup[:] = [0, 0, 1, 0, 0, 0]
r.update_scene(d, cam, opt); Image.fromarray(r.render()).save(out + '_side.png')
print('touching', touching)
