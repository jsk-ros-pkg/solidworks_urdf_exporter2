# hook_robot — a robot that hangs from a bar

A box body with a hook on top, a 240° arc of round wire, and two arms on
revolute joints at its sides. Hung on a horizontal bar, it swings by moving
its arms. The hook is a concave shape whose inside is what touches the bar,
which makes it the example for per-link collision geometry: the CAD mesh's
convex hull would fill the arc, so the hook's collision is a chain of 12
capsules instead (the `collision:` section of `hook_robot.joints.yaml`).
See [Collision geometry for simulation](../../docs/collision.md).

| Path | What it is |
| --- | --- |
| `cad/` | the SolidWorks files (open `hook_robot.SLDASM`; SolidWorks 2024 or later) |
| `graph.json`, `meshes/` | what `sw2urdf` extracted from `cad/` |
| `hook_robot.joints.yaml` | the joint config: two arm joints, the hook fixed to the body, the hook's capsules |
| `rl/` | MuJoCo MJX + Brax: learn to swing up over the bar and keep rotating |

`urdf/`, `package.xml` and `CMakeLists.txt` are not committed; rebuild them
without SolidWorks:

```bash
python -m sw2robot.exporter.build examples/hook_robot \
    --config examples/hook_robot/hook_robot.joints.yaml
```

The URDF has no capsule, so each capsule is written as a cylinder and two
spheres; the MuJoCo export (`--mujoco`) turns them back into native capsules.
