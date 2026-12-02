# jefy — a quadruped built from sub-assemblies

JEFY (**J**SK **E**ducational **F**our-legged walk**Y** robot) is the
quadruped of [build-your-own-arduino-rtos](https://github.com/iory/build-your-own-arduino-rtos),
driven by four KRS-3300 servos, one per hip. Unlike
`examples/quadruped`, its CAD is organised as SolidWorks sub-assemblies:
the body with its servos (`body_servo_krs`), a left and a right leg design
(`leg_left_krs`, `leg_right_krs`, each used twice) with their feet, and the
servo itself (`KRS3300`). That makes it the example for build variants.

| Path | What it is |
| --- | --- |
| `cad/` | the SolidWorks files, flat in one folder (open `jefy.SLDASM`; SolidWorks 2024 or later) |
| `graph.json`, `meshes/` | what `sw2urdf` extracted from `cad/` |
| `jefy.joints.yaml` | the joint config, with a `modules` variant |

`urdf/`, `package.xml` and `CMakeLists.txt` are not committed; rebuild them
without SolidWorks.

The robot with every part as its own link (70 links, 4 revolute joints):

```bash
python -m sw2robot.exporter.build examples/jefy \
    --config examples/jefy/jefy.joints.yaml
```

The `modules` variant, with the body and each leg as one link
(`urdf/jefy_modules.urdf`, 22 links). The four servo joints are found
from the CAD: each leg is screwed onto a servo horn, and the horn turns
with the leg.

```bash
python -m sw2robot.exporter.build examples/jefy \
    --config examples/jefy/jefy.joints.yaml --variant modules
```
