"""No broad ``except`` hides a failure without saying why.

A handler that catches ``Exception`` (or everything) and then neither uses
the exception, nor logs, nor raises turns a broken file or a bug into
"there is none".  The scan below finds every such handler in ``sw2robot/``;
each one left must be on the allow-list with the reason it may stay silent,
and an entry that no longer matches fails too, so the list only shrinks.
"""
import ast
import collections
import pathlib

PKG = pathlib.Path(__file__).resolve().parents[1] / "sw2robot"

NOT_YET = "not looked at yet"

# (file, function): (handlers there, why they may stay silent)
ALLOWED = {
    ("editor/core.py", "sw_session_status"): (1, "attaching to SolidWorks is a status hint; failing means not attachable"),
    ("editor/server/routes_joints.py", "JointRoutes._get_auto_limits_cancel"): (1, NOT_YET),
    ("editor/server/solidworks.py", "_acquire_sw"): (1, NOT_YET),
    ("editor/server/solidworks.py", "_configurations_of_locked"): (2, NOT_YET),
    ("editor/server/solidworks.py", "_keepalive_loop"): (2, NOT_YET),
    ("editor/server/solidworks.py", "_reap_pid_file"): (1, NOT_YET),
    ("editor/server/solidworks.py", "_shutdown_sw"): (1, NOT_YET),
    ("editor/server/solidworks.py", "_warm_sw"): (1, NOT_YET),
    ("editor/server/yamldoc.py", "_read_cfg"): (1, NOT_YET),
    ("editor/webserver.py", "_run_extract"): (1, NOT_YET),
    ("editor/webserver.py", "_run_extract.heartbeat"): (1, NOT_YET),
    ("exporter/export.py", "_tolerant_console"): (1, NOT_YET),
    ("exporter/inertia.py", "_declared_units"): (1, "falls back to a loader that reports the bad mesh"),
    ("exporter/inertia.py", "_merged_solid_props"): (1, "falls back to a loader that reports the bad mesh"),
    ("exporter/limb_mirror.py", "mirror_mesh_file"): (1, "an open mesh has no volume to orient; nothing to fix"),
    ("exporter/mate_relation.py", "MateRelation.free_axis"): (1, NOT_YET),
    ("exporter/mate_relation.py", "_concentric_axis_of"): (1, NOT_YET),
    ("exporter/mate_relation.py", "mate_relation"): (1, NOT_YET),
    ("exporter/mesh.py", "_compose_from_parts"): (1, NOT_YET),
    ("exporter/mesh.py", "_compose_from_parts.walk"): (3, NOT_YET),
    ("exporter/mesh.py", "_export_by_opening"): (2, NOT_YET),
    ("exporter/mesh.py", "_refresh_mass_with_config"): (1, NOT_YET),
    ("exporter/mesh.py", "_texture_files"): (2, NOT_YET),
    ("exporter/mesh.py", "active_config"): (1, NOT_YET),
    ("exporter/mirror.py", "apply_mirror_mass_inheritance"): (1, "closing a document it opened is cleanup"),
    ("exporter/modelparts/com_document.py", "_sw2urdf_attribute_string"): (1, NOT_YET),
    ("exporter/modelparts/com_document.py", "capture_deep_worlds"): (1, NOT_YET),
    ("exporter/modelparts/com_parts.py", "_face_normal_world"): (1, NOT_YET),
    ("exporter/modelparts/com_parts.py", "extract_components"): (2, NOT_YET),
    ("exporter/modelparts/mass.py", "_part_appearance"): (2, NOT_YET),
    ("exporter/modelparts/mass.py", "_part_material"): (2, NOT_YET),
    ("exporter/modelparts/mass.py", "_sw_mass_props"): (1, NOT_YET),
    ("exporter/modelparts/mass.py", "_sw_mass_props._arr"): (1, NOT_YET),
    ("exporter/modelparts/mass.py", "_sw_mass_props._axis"): (1, NOT_YET),
    ("exporter/modelparts/mass.py", "_sw_props_of"): (1, NOT_YET),
    ("exporter/names.py", "_load_cfg"): (1, NOT_YET),
    ("exporter/names.py", "joint_ids_by_child"): (1, NOT_YET),
    ("exporter/ros_export.py", "_MeshCache.measure"): (1, "a mesh that will not load is measured as absent; its conversion reports it"),
    ("exporter/ros_export.py", "build_ros_description._report"): (1, "a broken progress display must not stop the export"),
    ("exporter/ros_export.py", "build_ros_description._warm_coacd"): (1, "cache warm-up; the real error resurfaces in _emit_collision"),
    ("exporter/ros_export.py", "build_ros_description._warm_prim"): (1, "cache warm-up; the real error resurfaces in the expansion"),
    ("exporter/swcom.py", "SolidWorks.__init__"): (5, NOT_YET),
    ("exporter/swcom.py", "SolidWorks._begin_api_batch"): (1, NOT_YET),
    ("exporter/swcom.py", "SolidWorks._connect_pid"): (2, NOT_YET),
    ("exporter/swcom.py", "SolidWorks._end_api_batch"): (1, NOT_YET),
    ("exporter/swcom.py", "SolidWorks._reference_dirs"): (1, NOT_YET),
    ("exporter/swcom.py", "SolidWorks._register_search_folders"): (2, NOT_YET),
    ("exporter/swcom.py", "SolidWorks.close_doc"): (1, NOT_YET),
    ("exporter/swcom.py", "SolidWorks.open_copy"): (1, NOT_YET),
    ("exporter/swcom.py", "SolidWorks.shutdown"): (2, NOT_YET),
    ("exporter/swcom.py", "_load_modules"): (1, NOT_YET),
    ("exporter/swcom.py", "_prepare_gencache"): (1, NOT_YET),
    ("exporter/swcom.py", "_registered_typelib_versions"): (1, NOT_YET),
    ("exporter/swcom.py", "as_iface"): (1, NOT_YET),
    ("exporter/swcom.py", "resolve_lightweight_components"): (2, NOT_YET),
    ("exporter/swcom.py", "resolve_suppressed_components"): (2, NOT_YET),
    ("exporter/swcom.py", "rot_solidworks"): (1, NOT_YET),
    ("exporter/swcom.py", "safe_call"): (1, NOT_YET),
    ("exporter/swcom.py", "safe_prop"): (2, NOT_YET),
    ("exporter/swcom.py", "sldworks_pids"): (1, NOT_YET),
    ("exporter/swinstance.py", "_com_init"): (1, NOT_YET),
    ("exporter/swinstance.py", "_session_of"): (1, NOT_YET),
    ("exporter/validate.py", "_decode"): (1, "a mesh that will not load reads as dropped, and the warning names it"),
    ("exporter/validate.py", "_load_glb_verts"): (1, "a mesh that will not load reads as dropped, and the warning names it"),
}

_BROAD = {"Exception", "BaseException"}
# a call to one of these reports the failure
_REPORTS = {"print", "note", "warn", "warning", "error", "exception",
            "info", "debug", "critical", "_warn", "_prog_log"}


def _is_broad(handler):
    t = handler.type
    if t is None:
        return True
    for n in (t.elts if isinstance(t, ast.Tuple) else [t]):
        name = n.id if isinstance(n, ast.Name) else getattr(n, "attr", None)
        if name in _BROAD:
            return True
    return False


def _is_silent(handler):
    for node in ast.walk(ast.Module(body=handler.body, type_ignores=[])):
        if isinstance(node, ast.Raise):
            return False
        if (handler.name and isinstance(node, ast.Name)
                and node.id == handler.name):
            return False
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if name in _REPORTS or name.startswith(("log", "_log")):
                return False
    return True


def _walk(node, qual, rel, out):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef)):
            _walk(child, f"{qual}.{child.name}" if qual else child.name,
                  rel, out)
            continue
        if (isinstance(child, ast.ExceptHandler) and _is_broad(child)
                and _is_silent(child)):
            out.append((rel, qual or "<module>"))
        _walk(child, qual, rel, out)


def silent_handlers():
    """``[(file, function)]`` of every silent broad handler, one per handler."""
    out = []
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        _walk(ast.parse(path.read_text(encoding="utf-8")), "", rel, out)
    return out


def test_every_silent_broad_handler_is_allowed():
    found = collections.Counter(silent_handlers())
    allowed = {k: n for k, (n, _why) in ALLOWED.items()}
    new = {k: n for k, n in found.items() if n > allowed.get(k, 0)}
    assert new == {}, (
        "a broad except that neither uses the exception, nor logs, nor "
        "raises: catch the exception you expect, report the failure, or say "
        "why it may stay silent and add it to ALLOWED")


def test_no_allowed_entry_is_stale():
    found = collections.Counter(silent_handlers())
    stale = {k: (n, found.get(k, 0)) for k, (n, _why) in ALLOWED.items()
             if found.get(k, 0) < n}
    assert stale == {}, "drop or lower these ALLOWED entries"


def test_the_scan_sees_a_silent_handler():
    tree = ast.parse("def f():\n    try:\n        g()\n"
                     "    except Exception:\n        return None\n"
                     "def h():\n    try:\n        g()\n"
                     "    except Exception as e:\n        print(e)\n"
                     "def k():\n    try:\n        g()\n"
                     "    except OSError:\n        return None\n")
    out = []
    _walk(tree, "", "x.py", out)
    assert out == [("x.py", "f")]
