"""Python side of the editor UI fuzzer (tests/e2e/fuzz.mjs).

Reads one JSON request per line on stdin and answers one JSON line on stdout,
so the fuzzer pays the import cost once instead of once per check.

Requests
--------
``{"op": "check", "path": <joints.yaml>, "known_joints": [...]}``
    Load the file strictly (``jointcfg.loads``: a duplicate key or bad YAML is
    an error) and list ``jointcfg.validate`` problems.
``{"op": "build", "pkg_dir": <dir>, "work": <scratch dir>}``
    Build the package's joints.yaml with the exporter, as the CLI does, in a
    scratch copy of the package (in place when ``work`` is left out), and
    return the URDF's links and joints.
``{"op": "urdf", "path": <file.urdf>}``
    Return a URDF file's links and joints.
"""

import contextlib
import glob
import io
import json
import os
import shutil
import sys
import traceback
import xml.etree.ElementTree as ET


def _floats(text, n=3):
    """Parse a space-separated vector, padding a missing one with zeros.

    Parameters
    ----------
    text : str or None
        The attribute text.
    n : int
        The vector length.

    Returns
    -------
    list of float
        The values.
    """
    if not text:
        return [0.0] * n
    vals = [float(v) for v in text.split()]
    return (vals + [0.0] * n)[:n]


def urdf_summary(text):
    """Links and joints of a URDF document.

    Parameters
    ----------
    text : str
        The URDF XML.

    Returns
    -------
    dict
        ``{"links": [...], "joints": {name: {...}}}``.
    """
    root = ET.fromstring(text)
    links = sorted(link.get("name") for link in root.findall("link"))
    joints = {}
    for j in root.findall("joint"):
        origin = j.find("origin")
        axis = j.find("axis")
        joints[j.get("name")] = {
            "type": j.get("type"),
            "parent": j.find("parent").get("link"),
            "child": j.find("child").get("link"),
            "xyz": _floats(origin.get("xyz") if origin is not None else None),
            "rpy": _floats(origin.get("rpy") if origin is not None else None),
            "axis": (_floats(axis.get("xyz")) if axis is not None
                     else [1.0, 0.0, 0.0]),
        }
    return {"links": links, "joints": joints}


def check(req):
    """Strict load + validate of a joints.yaml.

    Parameters
    ----------
    req : dict
        The request.

    Returns
    -------
    dict
        ``{"ok": bool, "error": str or None, "problems": [str]}``.
    """
    from sw2robot.exporter import jointcfg

    with open(req["path"], encoding="utf-8") as f:
        text = f.read()
    try:
        cfg = jointcfg.loads(text)
    except Exception as e:  # any load failure is the finding
        return {"ok": False, "error": f"{type(e).__name__}: {e}",
                "problems": []}
    if not isinstance(cfg, dict):
        return {"ok": False, "error": f"top level is {type(cfg).__name__}",
                "problems": []}
    problems = jointcfg.validate(cfg, known_joints=req.get("known_joints"))
    return {"ok": True, "error": None, "problems": sorted(problems)}


def _scratch_copy(src, work):
    """Copy a package's files into ``work``, linking its directories.

    Parameters
    ----------
    src : str
        The package directory.
    work : str
        The scratch directory; emptied first.
    """
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    for name in os.listdir(src):
        path = os.path.join(src, name)
        if name == "urdf" or name.endswith("_description"):
            continue
        if os.path.isdir(path):
            os.symlink(os.path.abspath(path), os.path.join(work, name))
        else:
            shutil.copy2(path, os.path.join(work, name))


def build(req):
    """Build the package's joints.yaml the way the CLI does.

    Parameters
    ----------
    req : dict
        The request.

    Returns
    -------
    dict
        The URDF summary, plus the build's log tail on failure.
    """
    from sw2robot.exporter.export import build as export_build

    src = req["pkg_dir"]
    work = req.get("work") or src
    if work != src:
        _scratch_copy(src, work)
    cfgs = sorted(glob.glob(os.path.join(work, "*.joints.yaml")))
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            export_build(work, config_path=cfgs[0] if cfgs else None,
                         check_geometry=False)
    except Exception as e:  # the build failing is the finding
        return {"ok": False, "error": f"{type(e).__name__}: {e}",
                "log": out.getvalue()[-2000:]}
    urdfs = sorted(glob.glob(os.path.join(work, "urdf", "*.urdf")))
    if not urdfs:
        return {"ok": False, "error": "the build wrote no URDF",
                "log": out.getvalue()[-2000:]}
    with open(urdfs[0], encoding="utf-8") as f:
        return {"ok": True, **urdf_summary(f.read())}


def main():
    """Serve requests until stdin closes."""
    ops = {"check": check, "build": build,
           "urdf": lambda r: {"ok": True,
                              **urdf_summary(open(r["path"],
                                                  encoding="utf-8").read())}}
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        try:
            res = ops[req["op"]](req)
        except Exception as e:  # report, keep serving
            res = {"ok": False, "error": f"{type(e).__name__}: {e}",
                   "trace": traceback.format_exc()[-2000:]}
        res["id"] = req.get("id")
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
