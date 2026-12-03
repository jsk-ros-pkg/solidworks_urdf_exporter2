# Collision geometry for simulation

A link's collision shape decides how it touches the world in a simulator.
By default sw2robot uses the link's CAD mesh, and simulators such as MuJoCo
reduce a mesh to its convex hull. That is fine for a box, but it fills in the
concave shapes that catch or hold things: the inside of a hook, a slot, a cradle.
This page fixes that for a robot that hangs from a bar, checks the result in
MuJoCo, and then trains the robot to swing over the bar with reinforcement
learning.

<video controls muted loop playsinline width="100%" src="../images/collision_editor_demo.mp4"></video>

| | |
| --- | --- |
| Example | [`examples/hook_robot`](https://github.com/jsk-ros-pkg/solidworks_urdf_exporter2/tree/main/examples/hook_robot): a box body, a hook (a 240° arc of 8 mm wire) and two arms on revolute joints |
| You need | sw2robot; for section 3 `mujoco`; for section 4 an NVIDIA GPU with JAX, MuJoCo MJX and Brax |

## 1. Why the CAD mesh is not enough

The hook's convex hull closes the arc: the centre of the arc, 21 mm from the
wire, ends up inside solid material, so in a simulator the bar cannot sit in
the hook at all.

MuJoCo collides every mesh as its convex hull, so a better mesh does not
help. A CoACD convex decomposition keeps the arc open, but as many separate
meshes. For a hook the simpler answer is a few primitives that follow the
wire.

## 2. Collision primitives in the editor

Open the package and select the hook:

```bash
python -m sw2robot.exporter.build examples/hook_robot \
    --config examples/hook_robot/hook_robot.joints.yaml
sw2robot-web examples/hook_robot
```

The link panel's **Collision** section edits the selected link's collision:

- **source**: what the collision starts from: **CAD mesh** (the default),
  **convex hull**, **CoACD parts** (a convex decomposition, with its
  threshold and maximum number of parts), **mesh file** (a mesh of your own,
  in the part's coordinates) or **none**.
- **primitives**: boxes, cylinders, spheres and capsules, which either
  **replace the source** or **add to the source**.
- **fit**: fits primitives to the link's mesh and adds them to the list.
  **spheres** cover the solid the mesh encloses (the mesh itself, not its
  hull, so the inside of the arc stays open), to a **max error** (how far a
  sphere may reach past the part) or a **count**. A **capsule chain** follows
  a curve-like part (a hook, a rod, a handle) in a number of **segments**, or
  with as many as a max error needs. **pick region** fits only the part of
  the link within a radius of a clicked point.
- Click a primitive to tune it by hand: a gizmo in the 3D view (**move**,
  **rotate**, **resize**) and numeric fields in mm and degrees. **array**
  copies it along a line or round an axis.

Every change is one undo step; it is saved to the joint config and the URDF
is rebuilt.

How well each fit stands in for the hook (every fit covers the whole
surface of the wire):

| Fit | Primitives | Reaches past the wire (max) | Gap at the arc centre |
| --- | ---: | ---: | ---: |
| the CAD mesh itself | | | 21.0 mm |
| convex hull | 1 | | none (filled) |
| spheres, max error 4 mm | 33 | 5.9 mm | 15.9 mm |
| spheres, max error 2 mm | 75 | 4.0 mm | 17.9 mm |
| spheres, max error 1 mm | 276 | 3.1 mm | 18.5 mm |
| spheres, count 12 | 12 | 19.4 mm | 3.9 mm |
| capsule chain, 6 segments | 6 | 8.0 mm | 13.0 mm |
| capsule chain, 12 segments | 12 | 3.7 mm | 18.3 mm |

Twelve capsules are as tight as 75 spheres, with six times fewer
primitives to collide; they are what the example uses. The fits are also a
Python API, which is how the numbers above were measured:

```python
import xml.etree.ElementTree as ET

from sw2robot.exporter import collision_fit as F

pkg = "examples/hook_robot"
urdf = ET.parse(f"{pkg}/urdf/hook_robot.urdf").getroot()
mesh = F.link_mesh(urdf, pkg, "hook_1")        # link frame, metres
for prims in (F.fit_spheres(mesh, max_error=0.002),
              F.fit_capsule_chain(mesh, segments=12)):
    report = F.fit_report(mesh, prims)         # uncovered / overreach / count
    gap = F.union_signed_distance(prims, [[0.0, 0.0, 0.0]])[0]  # arc centre
    print(report, f"gap {gap * 1e3:.1f} mm")
```

The result is saved under `collision:` in `hook_robot.joints.yaml`; you can
also write it by hand:

```yaml
collision:
  hook_1:
    combine: replace          # the primitives replace the source
    primitives:
    - name: fit_capsule_0
      type: capsule
      xyz: [0.02563, 0.0, 0.04971]          # link frame, m
      rpy: [-3.04765, 0.0, 1.5708]
      radius: 0.00648
      length: 0.01301         # between the end-sphere centres
    - name: fit_capsule_1
      ...
```

The other keys (`mode: hull | coacd | file | none`, `coacd:` settings,
`file:`) are listed in the README under *Collision geometry per link*.

## 3. Check it in MuJoCo

Export with **⬇ MuJoCo (MJCF)** in the editor's **Export** panel, or:

```bash
python -m sw2robot.exporter.build examples/hook_robot \
    --config examples/hook_robot/hook_robot.joints.yaml --mujoco
```

URDF has no capsule, so the URDF carries each capsule as a cylinder and two
spheres; the MuJoCo export turns them back into one native `capsule` geom
each (12 in `hook_robot_mjcf/mjcf/hook_robot.xml`).

To hang the robot, the scene needs a bar. `examples/hook_robot/rl/build_scene.py`
builds the example with sw2robot, writes the MJCF, and adds a horizontal bar
(a 5 mm radius capsule), a 1 ms timestep and the contact setting below. It
also finds where the robot hangs at rest (`hang.json`):

```bash
cd examples/hook_robot/rl
python build_scene.py --arm-length 1 --arm-mass 1   # the robot as in the CAD
```

!!! warning "Contact stiffness"
    MuJoCo's default contact time constant (`solref="0.02 1"`) is too soft
    for a hook on a thin bar. Spinning at 20 rad/s, the bar sinks 10 mm
    into the 8 mm wire within 0.04 s and the hook drops off. With
    `solref="0.004 1"` (what `build_scene.py` sets on every geom) the bar
    sinks less than 0.7 mm. This keeps the bar from passing through the
    wire; it does not by itself keep a spinning robot on the bar. Keep the
    timestep well below the time constant (1 ms here).

A short check in CPU MuJoCo: put the robot on the bar at its rest pose and
let it hang for 5 s.

```python
import json
import math

import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path("models/scene_cpu.xml")
d = mujoco.MjData(m)
h = json.load(open("models/hang.json"))
a = h["pitch0"]                      # turned about the bar (world Y)
rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0],
                [-math.sin(a), 0, math.cos(a)]])
d.qpos[:3] = [0, 0, h["bar_height"]] - rot @ h["bar_point_base"]
d.qpos[3:7] = [math.cos(a / 2), 0, math.sin(a / 2), 0]
base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
while d.time < 5.0:
    mujoco.mj_step(m, d)
centre = d.xpos[base] + d.xmat[base].reshape(3, 3) @ h["arc_centre"]
print(f"arc centre {1e3 * math.hypot(centre[0], centre[2] - h['bar_height']):.1f}"
      " mm from the bar")     # about 14 mm: the bar rests on the inside of the arc
```

With the convex hull instead of the capsules, the arc centre is inside the
collision shape, so the bar cannot get into the hook at all.

## 4. Application: swing up with reinforcement learning

![The hook robot swinging over the bar in MuJoCo](images/hook_swing_up.gif){ width="320" }

[`examples/hook_robot/rl`](https://github.com/jsk-ros-pkg/solidworks_urdf_exporter2/tree/main/examples/hook_robot/rl)
trains a policy that starts from rest, pumps the body over the top of the bar
by moving the arms, and keeps rotating around it without coming off. It uses
MuJoCo MJX and Brax PPO on a GPU, 4096 robots in parallel.

| | |
| --- | --- |
| Model | the scene of section 3; the MJX copy uses boxes for the body and arm collision meshes (they are boxes in the CAD) and keeps the 12 hook capsules |
| Arms | 2× longer and 4× heavier than in the CAD, servo gains scaled with them; targets move at most 8 rad/s |
| Policy | arm position targets every 20 ms, from the body's angle and spin, the hook's position on the bar, the arm states and the energy |
| Training | three stages, each warm-started from the one before; about 12, 45 and 24 min on a single RTX 4080-class GPU (about 80 min in all) |

The arms are scaled because the CAD's arms (15 g, 100 mm) cannot put enough
energy into the 156 g body and hook to get them over the top with servos
limited to 8 rad/s. `build_scene.py --arm-length 2 --arm-mass 4` (the
default) stretches the arm meshes and their inertia; the CAD itself is not
changed.

Install (Linux with CUDA 12; Brax 0.14.2 needs a JAX before 0.10):

```bash
cd examples/hook_robot/rl
pip install -r requirements.txt     # jax[cuda12]==0.9.2, brax==0.14.2, mujoco, mujoco-mjx
python build_scene.py               # models/: scene_cpu.xml, scene_mjx.xml, hang.json
```

Train:

```bash
python train.py --out runs/stage1 --steps 30_000_000
python train.py --out runs/stage2 --steps 150_000_000 \
    --restore runs/stage1/params.pkl
python train.py --out runs/stage3 --steps 60_000_000 --episode-s 20 \
    --prog-cap 12 --e-clip 1.2 --restore runs/stage2/params.pkl
```

The reward pays for each new rotation reached from hanging, for every new
half turn, and for the body's mechanical energy, and penalises the hook
coming off the bar. A quarter of the training episodes start from a random
swinging or spinning state so the policy also learns what to do over the
top. Stage 3 runs 20 s episodes and caps the rewarded rotation rate at
12 rad/s: spinning faster than that earns no more progress reward.

Evaluate from rest, in MJX and in CPU MuJoCo (where the body and arms
collide as meshes), and render the CPU run:

```bash
python evaluate.py runs/stage3
MUJOCO_GL=egl python render.py runs/stage3     # runs/stage3/policy.gif
```

The policy behind the animation above, run from rest for 20 s:

| | MJX | CPU MuJoCo |
| --- | ---: | ---: |
| first over the top | 2.36 s | 2.32 s |
| full turns in 20 s | 72 | 71 |
| hook stays on the bar | yes | yes |
| arm speed, max (99th percentile) | 8.3 (6.4) rad/s | 11.8 (10.2) rad/s |
| servo torque, max (99th percentile) | 0.90 (0.62) N m | 1.97 (1.45) N m |

The arm *targets* never move faster than 8 rad/s, but the arms move faster
than that while following them, more so in CPU MuJoCo than in MJX. Check
the CPU numbers against a real servo's limits.
