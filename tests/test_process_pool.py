"""Process pools: made in one place, and their workers die with the parent.

A build stopped by its process id (SIGTERM, SIGKILL, "End task") used to
leave its pool workers running for good, still holding the build's stdout.
"""
import os
import pathlib
import re
import signal
import subprocess
import sys
import time

import pytest

PKG = pathlib.Path(__file__).resolve().parent.parent / "sw2robot"

_PARENT = r"""
import sys, time, multiprocessing
from sw2robot._process_pool import process_pool

if __name__ == "__main__":
    ctx = multiprocessing.get_context(sys.argv[1]) if sys.argv[1] != "default" else None
    pool = process_pool(2, mp_context=ctx)
    futs = [pool.submit(time.sleep, 120) for _ in range(2)]
    time.sleep(0.5)
    deadline = time.time() + 60
    while len(pool._processes) < 2 and time.time() < deadline:
        time.sleep(0.1)
    # make sure the workers are really running the task, i.e. are past start-up
    time.sleep(2)
    print(" ".join(str(p) for p in pool._processes), flush=True)
    time.sleep(120)
"""


def _alive(pid):
    if sys.platform == "win32":
        return False        # the stdout check below covers Windows
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


_CONTEXTS = ["spawn", "default"]


@pytest.mark.parametrize("context", _CONTEXTS)
def test_workers_end_when_parent_is_killed(tmp_path, context):
    script = tmp_path / "parent.py"
    script.write_text(_PARENT, newline="\n")
    env = dict(os.environ, PYTHONPATH=str(PKG.parent))
    proc = subprocess.Popen([sys.executable, str(script), context],
                            stdout=subprocess.PIPE, env=env, cwd=tmp_path)
    pids = []
    try:
        pids = [int(p) for p in proc.stdout.readline().split()]
        assert len(pids) == 2
        assert all(_alive(p) for p in pids) or sys.platform == "win32"
        kill = signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL
        os.kill(proc.pid, kill)
        # the workers inherit the parent's stdout: reading it to the end only
        # finishes once every one of them is gone
        try:
            proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            pytest.fail("pool workers outlived their killed parent")
        deadline = time.time() + 20
        while any(_alive(p) for p in pids) and time.time() < deadline:
            time.sleep(0.2)
        assert not [p for p in pids if _alive(p)]
    finally:
        if proc.poll() is None:
            proc.kill()
        for p in pids:
            if _alive(p):
                os.kill(p, signal.SIGKILL)


def test_no_process_pool_outside_the_helper():
    made_here = re.compile(r"ProcessPoolExecutor|multiprocessing\.Pool\b"
                           r"|from multiprocessing import .*\bPool\b"
                           r"|\.Pool\(")
    offenders = []
    for path in PKG.rglob("*.py"):
        if path.name == "_process_pool.py":
            continue
        text = path.read_text(encoding="utf-8")
        if made_here.search(text):
            offenders.append(str(path.relative_to(PKG)))
    assert not offenders, (
        "make process pools with sw2robot._process_pool.process_pool, so the "
        f"workers end with the parent: {offenders}")
