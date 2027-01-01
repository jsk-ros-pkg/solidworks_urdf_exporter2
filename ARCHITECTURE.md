# Architecture of sw2robot

For whoever is about to change the code: how the program is built up, which module decides what, and where a change goes. `tests/test_architecture_doc.py` holds this file to the code.

**How names are written here.** A module is written dotted (`sw2robot.exporter.pipeline`), a function or class as its module plus its name (`sw2robot.exporter.pipeline.normal_output`), a folder with a closing slash (`sw2robot/editor/server/`) and a test as its path (`tests/test_joint_types.py`). Every such name in backticks, and every name in the `layers` and `cycles` blocks below, must exist. File names such as `graph.json` or `joints.yaml` are not checked.

## 1. The flow

```
SolidWorks ─ extract ─┐
STEP ─ import_step ───┼─> graph.json + meshes/   (what the CAD says, as read)
GraphBuilder ─────────┘         │
                  <robot>.joints.yaml (what the CAD does not say)
                                │
        normal_output / variant_output ─> RobotOutput (URDF text, mass-only
                                │           links, loop closures, sensors)
                   PackageOptions ─> write_*_package ─> build_ros_description
                                │
              ROS 1 / ROS 2 package, Isaac Sim package, MuJoCo package
```

- The readers: `sw2robot.exporter.export.extract` drives SolidWorks through `sw2robot.exporter.swcom` and `sw2robot/exporter/modelparts/` (`com_parts`, `com_document`, `cad_record`); `sw2robot.exporter.import_step.import_step` reads a STEP file; `sw2robot.exporter.graph_builder.GraphBuilder` takes parts and joints from code. Each writes a `sw2robot.exporter.state.GraphState` (graph.json, schema in `sw2robot/exporter/graph.schema.json`) and the meshes. They record what the source says (mates, poses, joints a source declares) and leave the joints the CAD does not say to the build and to joints.yaml.
- The build: `sw2robot.exporter.export.build` loads the graph and the joints.yaml (writing a template with `sw2robot.exporter.jointcfg.write_template` when there is none) and asks `sw2robot.exporter.pipeline.normal_output`, or `sw2robot.exporter.pipeline.variant_output` for a build variant (`sw2robot.exporter.variant`). Both return a `sw2robot.exporter.pipeline.RobotOutput`, whose URDF has passed `sw2robot.exporter.output_gate.require_valid`.
- The packages: the options are one `sw2robot.exporter.package_options.PackageOptions`. `sw2robot.exporter.ros_export.write_ros_description_package` and `sw2robot.exporter.ros_export.write_isaac_package` call `sw2robot.exporter.ros_export.build_ros_description`; `sw2robot.exporter.mjcf_export.write_mjcf_package` writes a ROS package first and converts its URDF to MJCF.

The steps of `sw2robot.exporter.modelparts.assemble.build_model`, in order: check the whole config (`sw2robot.exporter.configschema.check`); read the SW2URDF add-in data and the representation policy (which sub-assemblies stay whole); `from_graph` (components, mate adjacency, grounded parts, excluded and hidden parts); `settle_parts`; resolve the `joints:` rows (and the SW2URDF tree when it is followed); choose the root; resolve per-link settings by `sw2robot.exporter.linkref.LinkIndex`; the ports; `build_tree` (joints, loop closures, root pose); CAD coordinate-system ports; review drives, unstated riders and couplings; mesh carrying; the `RobotModel`; mirrored limbs (`sw2robot.exporter.limb_mirror`); joint names; a last check of the link references.

## 2. A plain URDF, without CAD

`sw2robot.editor.core.load_module` reads a URDF the user opened; edits are kept as an overlay (`sw2robot.editor.state`, `sw2robot/editor/server/urdf_mode.py`) and `sw2robot.editor.core.build_urdf` writes the URDF with the overlay applied. It joins the first way at `sw2robot.exporter.ros_export.build_ros_description`, which takes that text as `urdf_text` (`sw2robot.editor.core.export_ros_package`). A CAD package exported from the editor goes the same way, with the build's `RobotOutput` as the base text (`sw2robot.editor.core.package_inputs`).

## 3. An edit in the editor

`sw2robot.editor.server.edit_front.run_edit` checks the request against the fields the edit declares, refuses what a plain URDF cannot take, and calls the edit's writer (in `routes_joints`, `routes_links`, `routes_robot`, `routes_collision`), which changes the joints.yaml text as a document that keeps its comments (`sw2robot.editor.server.yamldoc`, `sw2robot.exporter.jointsdoc`) and returns a `sw2robot.editor.server.edit_front.Save`. `sw2robot.editor.server.commit.edit_package` saves the text, rebuilds with `sw2robot.exporter.export.build`, compares the served robot before and after (`sw2robot.editor.server.commit.Robot`, one `Want` per item) and keeps the edit only when the robot has what was asked and nothing changed that the kind of edit does not own (`sw2robot.editor.server.commit.EDIT_KINDS`); otherwise the joints.yaml, the built files and the undo history are put back.

## 4. Layers

The shared helpers (`sw2robot._log`, `sw2robot._text_io`, `sw2robot._cached_file`, `sw2robot._process_pool`) are at the bottom, then the exporter, then the editor and the MCP server (`sw2robot.mcp_server`) side by side. Inside the editor, only the web server puts the server parts together.

```layers
sw2robot._log, sw2robot._text_io, sw2robot._cached_file, sw2robot._process_pool must not import sw2robot/exporter/, sw2robot/editor/, sw2robot.mcp_server
sw2robot/exporter/ must not import sw2robot/editor/, sw2robot.mcp_server
sw2robot/exporter/modelparts/ must not import sw2robot.exporter.pipeline, sw2robot.exporter.export, sw2robot.exporter.variant, sw2robot.exporter.ros_export, sw2robot.exporter.mjcf_export
sw2robot/editor/ must not import sw2robot.mcp_server
sw2robot.mcp_server must not import sw2robot/editor/
sw2robot/editor/ must not import sw2robot/editor/server/ (except sw2robot.editor.webserver)
sw2robot/editor/server/ must not import sw2robot.editor.webserver, sw2robot.editor.cli, sw2robot.editor.update
```

Each line is `A must not import B`, with the modules allowed anyway in `(except ...)`. Imports inside functions count; imports under `TYPE_CHECKING` do not.

## 5. Decided in one place

| Rule | Decided by | Guarded by |
|---|---|---|
| Which joint types move, take a range, an axis | `sw2robot.exporter.joint_types` | `tests/test_joint_types.py` |
| The line a concentric mate puts its parts on | `sw2robot.exporter.mate_relation.mate_axis_line` | `tests/test_mate_axis_one_place.py` |
| The shape and keys of joints.yaml | `sw2robot.exporter.configschema` | `tests/test_config_schema.py` |
| Who reads which joints.yaml section | `sw2robot.exporter.namecfg`, `sw2robot.exporter.sectioncfg` | `tests/test_config_section_readers.py` |
| What a colour value may be | `sw2robot.exporter.colorspec` | `tests/test_color_values.py` |
| Reading YAML text | `sw2robot.exporter.jointcfg.read_yaml` | `tests/test_yaml_loaders.py` |
| Which link a per-link key means | `sw2robot.exporter.linkref.LinkIndex` | `tests/test_link_key_consumers.py` |
| What a joint edit request means | `sw2robot.editor.server.joint_edits` | `tests/test_joint_edits_decided_once.py` |
| What a link or name edit request means | `sw2robot.editor.server.link_edits` | `tests/test_link_edits_decided_once.py` |
| Every CAD edit is saved, checked, kept or put back | `sw2robot.editor.server.commit.edit_package` | `tests/test_editor_edit_entry.py` |
| Which edits a plain URDF refuses | `sw2robot.editor.server.edit_front.plain_urdf_refusal` | `tests/test_urdf_mode_refused_edits.py` |
| Reuse of a generated file (inputs, never times) | `sw2robot._cached_file` | `tests/test_generated_file_keys.py` |
| Putting a cached or shared file in place | `sw2robot._cached_file` | `tests/test_cached_file_sites.py` |
| How many constraints a set of mate rows is | `sw2robot.exporter.mate_rank` | `tests/test_mate_rank_frame.py` |
| Every process pool (its workers end with the build) | `sw2robot._process_pool` | `tests/test_process_pool.py` |
| Every SVD | `sw2robot.exporter.linalg.svd` | `tests/test_exporter_svd.py` |
| No silent broad `except` | (allow-list in the test) | `tests/test_silent_handlers.py` |
| The options of a package export | `sw2robot.exporter.package_options` | `tests/test_package_options.py` |
| No URDF leaves that ROS would refuse | `sw2robot.exporter.output_gate` | `tests/test_output_gate.py` |
| Every path packages the same robot | `sw2robot.exporter.pipeline` | `tests/test_path_equivalence.py` |
| Layers and import cycles | this file | `tests/test_architecture_doc.py` |

## 6. Where to make a change

- **A new mate kind.** The reader that records it (`sw2robot/exporter/modelparts/cad_record.py`, `sw2robot.exporter.import_step` for STEP), the record in `sw2robot.exporter.state` and `sw2robot/exporter/graph.schema.json`, then its motion in `sw2robot.exporter.mate_relation` (the table of entity pairs). Tests: `tests/test_graph_schema.py`, `tests/test_mate_oracles.py`, `tests/test_mate_axis_one_place.py`.
- **A new joints.yaml key.** Describe it in `sw2robot.exporter.configschema`, read it in `sw2robot.exporter.sectioncfg` or `sw2robot.exporter.namecfg`, use it in the build step that needs it, and let `sw2robot.exporter.jointsdoc` write it when the editor edits it. Tests: `tests/test_config_schema.py`, `tests/test_config_section_readers.py`.
- **A new export option.** A field of `sw2robot.exporter.package_options`, handed on by `sw2robot.exporter.build`, `sw2robot.exporter.export.build`, `sw2robot.editor.cli` and `sw2robot/editor/server/export.py`, taken by its writer. Tests: `tests/test_package_options.py`, `tests/test_path_equivalence.py`.
- **A new edit.** The meaning of the request in `sw2robot.editor.server.joint_edits` or `sw2robot.editor.server.link_edits`; an `Edit` entry and writer in the `routes_*` module; its kind in `sw2robot.editor.server.commit.EDIT_KINDS`; the plain-URDF side in `sw2robot/editor/server/urdf_mode.py`; the page in `sw2robot/editor/web/`. Tests: `tests/test_editor_edit_entry.py`, `tests/test_editor_edit_routes.py`, `tests/test_edit_request_types.py`, `tests/test_urdf_mode_refused_edits.py`.
- **A new output format.** The format constants in `sw2robot.exporter.package_options`, the conversion in `sw2robot.exporter.ros_mesh`, the package layout in `sw2robot.exporter.ros_export` (or a writer of its own like `sw2robot.exporter.mjcf_export`). Tests: `tests/test_export_consumers.py`, `tests/test_package_options.py`, `tests/test_path_equivalence.py`.

## The modules

- Entry points: `sw2robot.exporter.extract`, `sw2robot.exporter.build`, `sw2robot.exporter.check`, `sw2robot.exporter.sim_check`, `sw2robot.exporter.schema`, `sw2robot.exporter.pack`, `sw2robot.exporter.swinstance`, `sw2robot.exporter.sw_metadata`, `sw2robot.editor.cli`, `sw2robot.editor.webserver`, `sw2robot.editor.__main__`, `sw2robot.mcp_server`.
- Reading the CAD: `sw2robot.exporter.dropped`, `sw2robot.exporter.geometry`, `sw2robot.exporter.textures`, `sw2robot.exporter.fastener_words`, `sw2robot/exporter/sw2urdf_import/` (the classic SW2URDF add-in's data).
- joints.yaml: `sw2robot.exporter.jointcfg`, `sw2robot.exporter.jointsdoc`, `sw2robot.exporter.jointref`, `sw2robot.exporter.configschema`, `sw2robot.exporter.namecfg`, `sw2robot.exporter.sectioncfg`, `sw2robot.exporter.colorspec`.
- The build steps: `sw2robot/exporter/modelparts/`, re-exported by `sw2robot.exporter.model`; `sw2robot.exporter.joint_types`, `sw2robot.exporter.linalg`, `sw2robot.exporter.mate_rank`, `sw2robot.exporter.link_table`, `sw2robot.exporter.report`, `sw2robot.exporter.validate`.
- Writing: `sw2robot.exporter.urdf_writer`, `sw2robot.exporter.output_gate`, `sw2robot.exporter.output_room`, `sw2robot.exporter.write_failure`, `sw2robot.exporter.package_file`, `sw2robot.exporter.collision_fit`, `sw2robot.exporter._coacd`, `sw2robot.exporter.ros_progress`.
- The editor: `sw2robot.editor.core` (the bridge without a UI), `sw2robot.editor.state`, `sw2robot.editor.autoinit` and `sw2robot.editor._autolimits_cli` (limits from collisions), `sw2robot.editor.servo_mapping`, `sw2robot.editor.imitation_generator`, `sw2robot.editor.package_uri`, `sw2robot.editor.update`, `sw2robot.editor.vendor_fetch`, and the request handlers in `sw2robot/editor/server/`.
- Every other module is in a cycle group below, with its subject in its docstring.

## 7. What is not tidy yet

These groups of modules import one another in a cycle (imports inside functions included). A module may leave a group, and then leaves the list; no module may join one and no new group may appear.

```cycles
sw2robot.exporter.configschema sw2robot.exporter.jointcfg sw2robot.exporter.namecfg sw2robot.exporter.sectioncfg

sw2robot.exporter.export sw2robot.exporter.output_room sw2robot.exporter.pipeline sw2robot.exporter.variant

sw2robot.editor.server.commit sw2robot.editor.server.joint_rows sw2robot.editor.server.package sw2robot.editor.server.variant_edits
sw2robot.editor.server.variants

sw2robot.editor.update sw2robot.editor.webserver

sw2robot.exporter.collision sw2robot.exporter.inertia sw2robot.exporter.instance_tree sw2robot.exporter.limb_mirror
sw2robot.exporter.link_settings sw2robot.exporter.linkref sw2robot.exporter.mass_model sw2robot.exporter.mate_relation
sw2robot.exporter.mesh sw2robot.exporter.mirror sw2robot.exporter.model sw2robot.exporter.modelparts.assemble
sw2robot.exporter.modelparts.cad_record sw2robot.exporter.modelparts.com_document sw2robot.exporter.modelparts.com_parts sw2robot.exporter.modelparts.config_tree
sw2robot.exporter.modelparts.expand sw2robot.exporter.modelparts.limits sw2robot.exporter.modelparts.loops sw2robot.exporter.modelparts.mass
sw2robot.exporter.modelparts.records sw2robot.exporter.modelparts.solver sw2robot.exporter.modelparts.sw2urdf sw2robot.exporter.modelparts.tree
sw2robot.exporter.name_index sw2robot.exporter.names sw2robot.exporter.pbr sw2robot.exporter.posed_mesh
sw2robot.exporter.read_failures sw2robot.exporter.representation sw2robot.exporter.rigid_groups sw2robot.exporter.ros_collision
sw2robot.exporter.ros_fold sw2robot.exporter.ros_mesh sw2robot.exporter.ros_sensors sw2robot.exporter.ros_source
sw2robot.exporter.screws sw2robot.exporter.snapshots sw2robot.exporter.state sw2robot.exporter.sw2urdf_import
sw2robot.exporter.sw2urdf_import.bridge sw2robot.exporter.sw2urdf_import.geometric sw2robot.exporter.sw_user_prefs sw2robot.exporter.swcom
```

The large last group is the model and the readers and writers around it: the build steps, the mesh and mass code, the SolidWorks COM readers and the ROS export parts reach one another through imports inside functions. Modules with several subjects: `sw2robot.exporter.export` holds the extract, the build, the package writing and their command lines; `sw2robot.editor.webserver` holds the HTTP handler and the server start; `sw2robot.exporter.ros_export` still hands out the names of its split parts; `sw2robot.editor.core` holds both the plain-URDF overlay and the package exports.
