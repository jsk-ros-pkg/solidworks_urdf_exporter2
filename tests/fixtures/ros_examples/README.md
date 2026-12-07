# Official SW2URDF examples

Test data for `tests/test_ros_examples_repro.py`, from the example assemblies of
[ros/solidworks_urdf_exporter](https://github.com/ros/solidworks_urdf_exporter) (MIT):
`3_DOF_ARM`, `4_WHEELER` and `ORIGINAL_3_DOF_ARM`, unchanged from that repository.

| File | What it is |
| --- | --- |
| `graph.json`, `meshes/`, `*_assembly.3dxml` | what `sw2robot.exporter.export` extracted from the example (SolidWorks 2023 SP5), with the `URDF Export Configuration (v1.4)` payload |
| `addin.urdf` | the URDF the add-in exported for the example, `examples/<name>/<name>_description/urdf/<name>_description.urdf` in that repository |

Absolute paths in `graph.json` are replaced by `C:\examples\<name>\...`, and the `<Author>` of every
`.3dxml` is empty.

The examples are under the MIT licence of that repository; its notice is in [`LICENSE`](LICENSE).
