"""One rule for reusing a generated file: the same inputs (sources by
content, options, version), never a comparison of times."""
import ast
import hashlib
import os
import pathlib

import pytest

from sw2robot import _cached_file
from sw2robot._cached_file import (
    Source,
    file_digest,
    input_key,
    key_path,
    make_keyed,
)

ROOT = pathlib.Path(__file__).resolve().parents[1] / "sw2robot"


def _write(path, data, mtime_ns=None):
    with open(path, "wb") as f:
        f.write(data)
    if mtime_ns is not None:
        os.utime(path, ns=(mtime_ns, mtime_ns))


def _copy_maker(src, calls):
    def write(tmp):
        calls.append(src)
        with open(src, "rb") as f, open(tmp, "wb") as out:
            out.write(f.read())
    return write


T0 = 1_700_000_000 * 10**9


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
def test_two_configurations_in_either_order_match_each_alone(tmp_path, order):
    content = {"a": b"base config a", "b": b"base config B!"}
    times = {"a": T0, "b": T0 - 10**9}  # b, put back later, is OLDER
    src, out = tmp_path / "base.3dxml", str(tmp_path / "base.3dxml.glb")
    for name in order:
        _write(src, content[name], times[name])
        make_keyed(out, _copy_maker(str(src), []), sources=[str(src)])
        with open(out, "rb") as f:
            assert f.read() == content[name]


def test_unchanged_inputs_are_not_made_again(tmp_path):
    src, out = tmp_path / "arm.stl", str(tmp_path / "arm.glb")
    _write(src, b"arm", T0)
    calls = []
    make_keyed(out, _copy_maker(str(src), calls), sources=[str(src)])
    make_keyed(out, _copy_maker(str(src), calls), sources=[str(src)])
    assert len(calls) == 1
    make_keyed(out, _copy_maker(str(src), calls), sources=[str(src)],
               values=[2])                      # another code version
    assert len(calls) == 2


def test_file_of_an_earlier_version_without_record_is_made_again(tmp_path):
    src, out = tmp_path / "plate.stl", tmp_path / "plate.glb"
    _write(src, b"plate", T0)
    _write(out, b"old", T0 + 10**9)            # newer than its source
    make_keyed(str(out), _copy_maker(str(src), []), sources=[str(src)])
    assert out.read_bytes() == b"plate"
    assert os.path.exists(key_path(str(out)))
    # one record per file: making it again replaces it, nothing piles up
    _write(src, b"plate 2", T0)
    make_keyed(str(out), _copy_maker(str(src), []), sources=[str(src)])
    assert sorted(os.listdir(tmp_path)) == sorted(
        ["plate.stl", "plate.glb", ".plate.glb.key"])


def test_unchanged_source_is_read_once(tmp_path, monkeypatch):
    src = tmp_path / "base.stl"
    _write(src, b"x" * 1000, T0)
    file_digest(str(src))
    opened = []
    real_open = open

    def counting_open(path, *a, **k):
        opened.append(path)
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", counting_open)
    file_digest(str(src))
    assert str(src) not in [str(p) for p in opened]
    monkeypatch.undo()
    _write(src, b"y" * 1000, T0 - 10**9)       # older, same size
    assert file_digest(str(src)) == hashlib.sha256(b"y" * 1000).digest()


@pytest.mark.parametrize("order", [("x", "y"), ("y", "x")])
def test_two_planes_and_sources_get_their_own_names(tmp_path, order):
    src = tmp_path / "arm.stl"
    _write(src, b"arm", T0)
    names = {p: input_key(Source(str(src)), p).hexdigest() for p in order}
    assert names["x"] != names["y"]
    _write(src, b"arm v0", T0 - 10**9)          # replaced by an older file
    assert input_key(Source(str(src)), "x").hexdigest() != names["x"]


def test_editor_glb_follows_the_source_content(tmp_path, monkeypatch):
    import trimesh

    from sw2robot.editor.server import meshes

    def load(path):
        size = float(len(pathlib.Path(path).read_bytes()))
        return trimesh.creation.box(extents=(size, size, size))

    monkeypatch.setattr(trimesh, "load", load)
    src = str(tmp_path / "base.3dxml")

    def extent():
        return round(float(trimesh.load_mesh(src + ".glb").extents[0]), 6)

    _write(src, b"x" * 20, T0)
    meshes._convert_3dxml_to_glb(src)
    assert extent() == 0.02
    _write(src, b"x" * 10, T0 - 10**9)         # the other config, older
    meshes._convert_3dxml_to_glb(src)
    assert extent() == 0.01
    calls = []
    meshes._convert_3dxml_to_glb(src, calls)
    assert calls == []                          # unchanged: used again


# Files that still compare or keep modification times themselves; this list
# only gets shorter.  Everything new asks sw2robot._cached_file.
_MTIME_LEFT = {
    "editor/server/collision.py": 1,   # in-memory key of the live URDF
    "editor/server/variants.py": 1,    # in-memory key of a read file
    "editor/webserver.py": 1,          # HTTP version tag, not a cache
    "exporter/export.py": 2,           # part frames cache of CAD files
    "exporter/inertia.py": 2,          # in-memory unit lookup key
    "exporter/mesh.py": 3,             # CAD mesh cache vs SolidWorks files
    "exporter/ros_export.py": 1,       # in-memory decoded-mesh key
}


def _mtime_uses(tree):
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in (
                "getmtime", "st_mtime", "st_mtime_ns"):
            n += 1
    return n


def test_no_module_reads_modification_times_outside_the_helper():
    found = {}
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        if rel == "_cached_file.py":
            continue
        n = _mtime_uses(ast.parse(path.read_text(encoding="utf-8")))
        if n:
            found[rel] = n
    extra = {k: v for k, v in found.items() if v > _MTIME_LEFT.get(k, 0)}
    assert not extra, (
        f"modification times read outside sw2robot._cached_file: {extra}; "
        "name or check the file with input_key / make_keyed instead")
    assert "_stat_key" in vars(_cached_file)
