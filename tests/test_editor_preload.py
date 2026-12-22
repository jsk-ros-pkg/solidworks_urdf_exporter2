"""The editor imports its handlers' modules before it serves (issue #424).

Each request runs on its own thread.  Two of the page's first calls used to
be the first to import ``skrobot.utils`` through two different submodules,
and Python's import locks broke the cycle with ``_DeadlockError`` -- a 500
on the first page load.  :func:`webserver.serve` now imports every module a
handler imports lazily before it binds the socket.
"""

import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from sw2robot.editor import webserver

OURS = ("sw2robot", "skrobot")
# Lazy imports that never run on a request thread.
NOT_ON_A_REQUEST = {
    "sw2robot",                          # `from .. import __version__`
    "sw2robot.editor._autolimits_cli",   # main()'s CLI subcommand
}


def _lazy_imports():
    """Every sw2robot / skrobot module imported inside a function of
    webserver.py or of a module in server/, with relative imports resolved
    and ``from pkg import submodule`` read as the submodule."""
    editor = Path(webserver.__file__).parent
    fns = [("sw2robot.editor" + ("" if p.parent == editor else ".server"), fn)
           for p in (editor / "webserver.py", *(editor / "server").glob("*.py"))
           for fn in ast.walk(ast.parse(p.read_text(encoding="utf-8")))]
    found = set()
    for package, fn in fns:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Import):
                found.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    pkg = package.rsplit(".", node.level - 1)[0]
                    base = f"{pkg}.{base}" if base else pkg
                if base.split(".")[0] not in OURS:
                    continue
                found.add(base)
                spec = importlib.util.find_spec(base)
                if spec.submodule_search_locations is None:
                    continue                 # a module: names are attributes
                for a in node.names:
                    sub = f"{base}.{a.name}"
                    if importlib.util.find_spec(sub) is not None:
                        found.add(sub)
    return {m for m in found if m.split(".")[0] in OURS}


def test_preload_covers_every_lazy_import_in_the_handlers():
    lazy = _lazy_imports() - NOT_ON_A_REQUEST
    # the two entry points of the reported deadlock are among them (the
    # variant preview reaches urdf_writer through exporter.pipeline, which
    # imports it at module level)
    assert {"skrobot.utils.convex_decomposition",
            "sw2robot.exporter.pipeline"} <= lazy
    # a fresh interpreter, so this test process's imports cannot hide a gap
    out = subprocess.run(
        [sys.executable, "-c",
         "import json, sys\n"
         "from sw2robot.editor import webserver\n"
         "webserver._preload_modules()\n"
         "print(json.dumps(sorted(sys.modules)))"],
        capture_output=True, text=True, check=True, timeout=120)
    loaded = set(json.loads(out.stdout.splitlines()[-1]))
    assert sorted(lazy - loaded) == []
    # skrobot.utils.inertia arrives through the package, not on its own
    assert {"skrobot.utils", "skrobot.utils.inertia"} <= loaded


class _Started(Exception):
    """Stops ``serve`` at its first side effect (nothing is bound)."""


def test_serve_preloads_before_any_other_thread_starts(monkeypatch):
    calls = []
    monkeypatch.setattr(webserver, "_preload_modules",
                        lambda: calls.append("preload"))

    def _reap():
        calls.append("reap")
        raise _Started()

    monkeypatch.setattr(webserver, "_reap_orphaned_sw", _reap)
    with pytest.raises(_Started):
        webserver.serve(open_browser=False)
    assert calls == ["preload", "reap"]
