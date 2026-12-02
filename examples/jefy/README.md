# jefy — a quadruped built from sub-assemblies

A four-legged robot driven by four KRS-3300 servos, one per hip. Unlike
`examples/quadruped`, its CAD is organised as SolidWorks sub-assemblies:
the body with its servos (`body_servo_krs`), a left and a right leg design
(`leg_left_krs`, `leg_right_krs`, each used twice) with their feet, and the
servo itself (`KRS3300`).

| Path | What it is |
| --- | --- |
| `cad/` | the SolidWorks files, flat in one folder (open `jefy.SLDASM`; SolidWorks 2024 or later) |
| `graph.json`, `meshes/` | what `sw2urdf` extracted from `cad/` |
| `jefy.joints.yaml` | the joint config |

`urdf/`, `package.xml` and `CMakeLists.txt` are not committed; rebuild them
without SolidWorks (70 links, 4 revolute joints):

```bash
python -m sw2robot.exporter.build examples/jefy \
    --config examples/jefy/jefy.joints.yaml
```
