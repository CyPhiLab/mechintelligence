"""Simulate the Spirob curling down around a fixed horizontal bar.

The scene is spirob_mujoco's cylinder.xml with the floor made non-colliding (the arm hangs in
the air, as on the lab rig) and a fixed bar added. Tendons 2 and 3 (the two lower ones) are
pulled together through the fitted current-mode drive model, so the arm curls straight down.
"""
import os, sys, json
import numpy as np
import mujoco

# Path to a checkout of CyPhiLab/spirob_mujoco (the robot model and its fitted drive model).
SPIROB = os.environ.get('SPIROB_MUJOCO', os.path.expanduser('~/spirob_mujoco'))
SCENE = os.path.join(SPIROB, 'models', 'scenes', 'cylinder.xml')


def make(bar_y, bar_z, bar_r):
    spec = mujoco.MjSpec.from_file(SCENE)
    spec.visual.global_.offwidth = 1600
    spec.visual.global_.offheight = 1600
    fl = spec.geom('floor'); fl.contype = 0; fl.conaffinity = 0
    b = spec.worldbody.add_body(name='bar', pos=[0, bar_y, bar_z])
    b.add_geom(name='bar', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[bar_r, 0.12, 0],
               quat=[0.7071068, 0, 0.7071068, 0], rgba=[0.8, 0.8, 0.78, 1], friction=[0.8, 0.05, 0.01],
               contype=1, conaffinity=1, group=2)
    return spec.compile()


def run(bar_y=0.33, bar_z=0.06, bar_r=0.035, cur=-0.9, T=6.0, top=-0.2):
    m = make(bar_y, bar_z, bar_r); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key('zero').id)
    d.qpos[m.jnt_qposadr[m.body('crossbar_body').jntadr[0]]:][:3] = [2, 2, 0.05]   # park the old cylinder
    bar = m.geom('bar').id
    n = int(T / m.opt.timestep)
    for k in range(n):
        s = min(1.0, k / (0.6 * n))                     # ramp the pull over 60 % of the run
        d.ctrl[:] = [top, -0.3 + s * (cur + 0.3), -0.3 + s * (cur + 0.3)]
        mujoco.mj_step(m, d)
    touching = sorted({m.geom_bodyid[c.geom1 if c.geom2 == bar else c.geom2]
                       for c in d.contact[:d.ncon] if bar in (c.geom1, c.geom2)})
    return m, d, touching


if __name__ == '__main__':
    args = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    m, d, t = run(**args)
    tip = m.body('segment_25__configuration_default').id
    print('touching bodies', t, 'tip', d.xpos[tip].round(3))
