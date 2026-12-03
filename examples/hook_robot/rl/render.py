"""Render the CPU trajectory of ``evaluate.py`` as a GIF.

    MUJOCO_GL=egl python render.py runs/stage3 [--seconds 6] [--size 320]

Writes ``<run>/policy.gif``, seen along the bar.
"""
import argparse
import os

import mujoco
import numpy as np
from PIL import Image

FPS = 25
GIF_S = 6.0
SIZE = 320                      # px
CAMERA = {"distance": 0.8, "azimuth": 90.0, "elevation": -5.0}
VISIBLE_GROUPS = (0, 2)         # the bar and the visual meshes


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--seconds", type=float, default=GIF_S)
    ap.add_argument("--size", type=int, default=SIZE)
    args = ap.parse_args()
    traj = np.load(os.path.join(args.run, "eval_traj.npz"))
    qpos, ctrl_dt = traj["qpos"], float(traj["ctrl_dt"])
    m = mujoco.MjModel.from_xml_path(str(traj["scene"]))
    d = mujoco.MjData(m)
    bar = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "bar")
    cam = mujoco.MjvCamera()
    cam.lookat[:] = m.geom_pos[bar]
    cam.distance = CAMERA["distance"]
    cam.azimuth = CAMERA["azimuth"]
    cam.elevation = CAMERA["elevation"]
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    for g in VISIBLE_GROUPS:
        opt.geomgroup[g] = 1
    every = max(1, round(1.0 / FPS / ctrl_dt))
    n = min(len(qpos), round(args.seconds / ctrl_dt) + 1)
    frames = []
    with mujoco.Renderer(m, args.size, args.size) as renderer:
        for i in range(0, n, every):
            d.qpos[:] = qpos[i]
            mujoco.mj_forward(m, d)
            renderer.update_scene(d, camera=cam, scene_option=opt)
            frames.append(Image.fromarray(renderer.render()))
    out = os.path.join(args.run, "policy.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=int(1000 / FPS), loop=0)
    print(f"{out}: {len(frames)} frames")


if __name__ == "__main__":
    main()
