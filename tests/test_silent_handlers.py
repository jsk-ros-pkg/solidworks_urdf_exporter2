"""No broad ``except`` hides a failure without saying why.

A handler that catches ``Exception`` (or everything) and then neither raises,
nor calls a reporting function (a logger's, or one that answers it), nor
hands the exception on as a result (returns it, or puts it in an answer or a
list of shown errors) turns a broken file or a bug into "there is none".
Only mentioning the exception (``_ = e``) is not reporting it, and ``print``
counts only in the files that talk to a live SolidWorks (PRINT_REPORTS).  The scan below finds every such handler in ``sw2robot/``;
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
    ("editor/server/yamldoc.py", "_read_cfg"): (1, NOT_YET),
    ("exporter/inertia.py", "_declared_units"): (1, "falls back to a loader that reports the bad mesh"),
    ("exporter/inertia.py", "_merged_solid_props"): (1, "falls back to a loader that reports the bad mesh"),
    ("exporter/limb_mirror.py", "mirror_mesh_file"): (1, "an open mesh has no volume to orient; nothing to fix"),
    ("exporter/names.py", "_load_cfg"): (1, NOT_YET),
    ("exporter/names.py", "joint_ids_by_child"): (1, NOT_YET),
    ("exporter/ros_export.py", "_MeshCache.measure"): (1, "a mesh that will not load is measured as absent; its conversion reports it"),
    ("exporter/ros_export.py", "build_ros_description._report"): (1, "a broken progress display must not stop the export"),
    ("exporter/ros_export.py", "build_ros_description._warm_coacd"): (1, "cache warm-up; the real error resurfaces in _emit_collision"),
    ("exporter/ros_export.py", "build_ros_description._warm_prim"): (1, "cache warm-up; the real error resurfaces in the expansion"),
    ("exporter/validate.py", "_decode"): (1, "a mesh that will not load reads as dropped, and the warning names it"),
    ("exporter/validate.py", "_load_glb_verts"): (1, "a mesh that will not load reads as dropped, and the warning names it"),
    ("editor/server/solidworks.py", "_acquire_sw"): (1, "no attachable SolidWorks is an ordinary answer: it says so through progress and starts its own"),
    ("editor/server/solidworks.py", "_configurations_of_locked"): (2, 'answers "unavailable" (or tries a fresh session), which the caller shows'),
    ("editor/server/solidworks.py", "_keepalive_loop"): (2, 'a ping that fails is the answer "not alive" (the loop restarts it); the other is cleanup of a dead session'),
    ("editor/server/solidworks.py", "_shutdown_sw"): (1, "cleanup after the work is done: a document or session left open harms nothing"),
    ("editor/server/solidworks.py", "_warm_sw"): (1, "cleanup after the work is done: a document or session left open harms nothing"),
    ("editor/webserver.py", "_run_extract"): (1, "cleanup after a cancelled extraction"),
    ("exporter/mesh.py", "_compose_from_parts"): (1, "cleanup after the work is done: a document or session left open harms nothing"),
    ("exporter/mesh.py", "_compose_from_parts.walk"): (2, "cleanup, and a save that falls back to opening the file (export_failed stops a dead SolidWorks; a failed fallback is printed)"),
    ("exporter/mesh.py", "_export_by_opening"): (2, "cleanup, and a bulk resolve that is often a no-op (raise_if_dead; the per-component resolve after it reports)"),
    ("exporter/mesh.py", "_refresh_mass_with_config"): (1, "cleanup after the work is done: a document or session left open harms nothing"),
    ("exporter/mesh.py", "active_config"): (1, 'None means "not known", and _show_config then switches anyway; raise_if_dead stops a dead SolidWorks'),
    ("exporter/mirror.py", "apply_mirror_mass_inheritance"): (1, "closing a document it opened is cleanup"),
    ("exporter/modelparts/com_document.py", "capture_deep_worlds"): (1, "a hidden component is left out of the build; raise_if_dead stops a dead SolidWorks"),
    ("exporter/modelparts/com_document.py", "resolve_sw2urdf_pids"): (1, "counted and told once after the loop with the first failure; raise_if_dead stops a dead SolidWorks"),
    ("exporter/modelparts/com_parts.py", "_face_normal_world"): (1, "its caller warns that the hinge's angle faces could not be read; raise_if_dead stops a dead SolidWorks"),
    ("exporter/modelparts/com_parts.py", "extract_components"): (1, "the remaining DOFs are informational (nothing is built from them); raise_if_dead stops a dead SolidWorks"),
    ("exporter/modelparts/mass.py", "_sw_mass_props"): (1, "probes a member some SolidWorks versions lack (ordinary there); raise_if_dead stops a dead one; which exception that is is not yet checked on a real SolidWorks"),
    ("exporter/modelparts/mass.py", "_sw_mass_props._arr"): (1, "probes a member some SolidWorks versions lack (ordinary there); raise_if_dead stops a dead one; which exception that is is not yet checked on a real SolidWorks"),
    ("exporter/modelparts/mass.py", "_sw_mass_props._axis"): (1, "probes a member some SolidWorks versions lack (ordinary there); raise_if_dead stops a dead one; which exception that is is not yet checked on a real SolidWorks"),
    ("exporter/swcom.py", "SolidWorks.__init__"): (3, "a typed dispatch that falls back to a dynamic one, a cosmetic Visible, and cleanup of a failed start before it raises"),
    ("exporter/swcom.py", "SolidWorks._begin_api_batch"): (1, "not settable on this SolidWorks: the batch only goes slower"),
    ("exporter/swcom.py", "SolidWorks._connect_pid"): (1, "a typed dispatch that falls back to the dynamic one"),
    ("exporter/swcom.py", "SolidWorks._end_api_batch"): (1, "cleanup after the work is done: a document or session left open harms nothing"),
    ("exporter/swcom.py", "SolidWorks._register_search_folders"): (1, "an optional search preference; a reference it fails to find shows up as a missing part; not yet checked on a real SolidWorks"),
    ("exporter/swcom.py", "SolidWorks.close_doc"): (1, "cleanup after the work is done: a document or session left open harms nothing"),
    ("exporter/swcom.py", "SolidWorks.open_copy"): (1, "a bulk resolve that is often a no-op (raise_if_dead; the per-component resolve after it reports)"),
    ("exporter/swcom.py", "SolidWorks.shutdown"): (2, "cleanup after the work is done: a document or session left open harms nothing"),
    ("exporter/swcom.py", "_load_modules"): (1, "a type library version that is not installed: the next one is tried"),
    ("exporter/swcom.py", "as_iface"): (1, "an object without that interface is returned as it is: an ordinary answer"),
    ("exporter/swcom.py", "ensure_alive"): (1, "a probe that answers with an error is still alive; raise_if_dead stops a dead one"),
    ("exporter/swcom.py", "rot_solidworks"): (1, "a running-object entry that cannot name itself belongs to another program"),
    ("exporter/swcom.py", "safe_call"): (1, "the generic probe: None is its answer; a read the robot depends on reports the None (read_failures)"),
    ("exporter/swcom.py", "safe_prop"): (2, "the generic probe: None is its answer; a read the robot depends on reports the None (read_failures)"),
    ("exporter/swinstance.py", "stop_solidworks"): (1, "cleanup when stopping; it tells the failure through progress()"),
}

_BROAD = {"Exception", "BaseException"}
# a call to one of these reports the failure: the logging methods, and the
# few functions that hand it to the user (an answer, a status, a finding)
_REPORTS = {"debug", "info", "warning", "error", "exception", "critical",
            "_send_failure", "_send_json", "_status_error", "_warn", "note",
            "record"}
# a list, key, keyword or name with one of these words holds failures that
# are shown (an answer's "error", a job's status, a finding's note)
_SHOWN = ("err", "finding", "problem", "warn", "issue", "note")
# these files talk to a live SolidWorks and still report with print: another
# change is in progress there, and they are not touched until it lands
PRINT_REPORTS = {
    "exporter/mesh.py", "exporter/mirror.py", "exporter/swcom.py",
    "exporter/swinstance.py", "exporter/model.py", "exporter/extract.py",
    "exporter/modelparts/com_document.py", "exporter/modelparts/com_parts.py",
}


def _is_broad(handler):
    t = handler.type
    if t is None:
        return True
    for n in (t.elts if isinstance(t, ast.Tuple) else [t]):
        name = n.id if isinstance(n, ast.Name) else getattr(n, "attr", None)
        if name in _BROAD:
            return True
    return False


def _name(node):
    """The last name of ``node`` (``a.b.c`` -> ``c``), "" for none."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        key = node.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return key.value
        return _name(node.value)
    return ""


def _shown(node):
    return any(w in _name(node).lower() for w in _SHOWN)


def _mentions(node, var):
    return var is not None and node is not None and any(
        isinstance(n, ast.Name) and n.id == var for n in ast.walk(node))


def _reports(node, var, rel):
    """Whether ``node`` of a handler binding ``var`` reports the failure:
    raises, calls a reporting function, or hands the exception on as a
    result (returns it, or adds it to a list or key of shown failures)."""
    if isinstance(node, ast.Raise):
        return True
    if isinstance(node, ast.Call):
        name = _name(node.func)
        if name in _REPORTS or (name == "print" and rel in PRINT_REPORTS):
            return True
        if any(k.arg and _shown(ast.Name(k.arg)) and _mentions(k.value, var)
               for k in node.keywords):
            return True
        if name in ("append", "extend", "add", "insert") \
                and isinstance(node.func, ast.Attribute) \
                and _shown(node.func.value) \
                and any(_mentions(a, var) for a in node.args):
            return True
    if isinstance(node, (ast.Return, ast.Yield)):
        return _mentions(node.value, var)
    if isinstance(node, (ast.Assign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) \
            else [node.target]
        pairs = [(t, node.value) for t in targets]
        pairs += [p for t in targets
                  if isinstance(t, ast.Tuple) and isinstance(node.value, ast.Tuple)
                  for p in zip(t.elts, node.value.elts)]
        return any(_mentions(v, var) and _shown(t) for t, v in pairs)
    if isinstance(node, ast.Dict):
        return any(_mentions(v, var) and isinstance(k, ast.Constant)
                   and _shown(ast.Subscript(value=ast.Name("_"), slice=k))
                   for k, v in zip(node.keys, node.values))
    return False


def _is_silent(handler, rel=""):
    """Whether a broad ``handler`` of the file ``rel`` reports nothing (the
    one place that decides it, see :func:`_reports`)."""
    return not any(
        _reports(node, handler.name, rel)
        for node in ast.walk(ast.Module(body=handler.body, type_ignores=[])))


def _walk(node, qual, rel, out):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef)):
            _walk(child, f"{qual}.{child.name}" if qual else child.name,
                  rel, out)
            continue
        if (isinstance(child, ast.ExceptHandler) and _is_broad(child)
                and _is_silent(child, rel)):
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
        "a broad except that neither raises, nor reports, nor hands the "
        "exception on: catch the exception you expect, report the failure, or say "
        "why it may stay silent and add it to ALLOWED")


def test_no_allowed_entry_is_stale():
    found = collections.Counter(silent_handlers())
    stale = {k: (n, found.get(k, 0)) for k, (n, _why) in ALLOWED.items()
             if found.get(k, 0) < n}
    assert stale == {}, "drop or lower these ALLOWED entries"


def _scan(source, rel="x.py"):
    out = []
    _walk(ast.parse(source), "", rel, out)
    return [q for _r, q in out]


def _handler(name, body):
    return (f"def {name}():\n    try:\n        g()\n"
            f"    except Exception as e:\n        {body}\n")


def test_the_scan_sees_a_silent_handler():
    tree = ast.parse("def f():\n    try:\n        g()\n"
                     "    except Exception:\n        return None\n"
                     "def h():\n    try:\n        g()\n"
                     "    except Exception as e:\n        log.warning(e)\n"
                     "def k():\n    try:\n        g()\n"
                     "    except OSError:\n        return None\n")
    out = []
    _walk(tree, "", "x.py", out)
    assert out == [("x.py", "f")]


def test_mentioning_the_exception_is_not_reporting_it():
    silent = {"underscore": "_ = e", "str": "str(e)", "call": "g(e)",
              "kept": "last = e", "printed": "print(e)"}
    src = "".join(_handler(n, b) for n, b in silent.items())
    assert _scan(src) == list(silent)


def test_a_handler_that_hands_the_failure_on_reports_it():
    reporting = {"raised": "raise", "logged": "logger.error(e)",
                 "returned": "return e", "listed": "errors.append(str(e))",
                 "answered": "self._send_json({'error': str(e)}, 400)",
                 "status": "job.update(error=repr(e))",
                 "keyed": "out['error'] = str(e)"}
    src = "".join(_handler(n, b) for n, b in reporting.items())
    assert _scan(src) == []


def test_print_reports_only_in_the_files_that_talk_to_solidworks():
    src = _handler("p", "print(e)")
    assert _scan(src, "editor/core.py") == ["p"]
    assert _scan(src, sorted(PRINT_REPORTS)[0]) == []
