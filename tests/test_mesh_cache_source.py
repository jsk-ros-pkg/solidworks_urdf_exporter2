"""A cached mesh is reused only for the part file it was made from.

The mesh cache is keyed on the link name.  A part swapped in the assembly for
another file of the same name (``vendor_b/plate.SLDPRT`` for
``vendor_a/plate.SLDPRT``) keeps that name, and when the other file is older
than the mesh the mtime gate passes as well: the old shape was kept while
graph.json carried the new file.  Every exporter asks one rule,
:func:`~sw2robot.exporter.mesh._cache_reusable`, which compares the source the
manifest records.  SolidWorks is stubbed.
"""
import json
import os
from types import SimpleNamespace

import pytest

from sw2robot.exporter import mesh as mesh_mod
from sw2robot.exporter.mesh import (
    _MIN_MESH_BYTES,
    CadSources,
    _cache_reusable,
    _manifest_record,
    export_meshes,
    export_part_mesh,
    export_subgraph_meshes,
)

OLD, MESH, NEW = 1000, 2000, 3000


def _file(path, mtime):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * _MIN_MESH_BYTES)
    os.utime(path, (mtime, mtime))
    return str(path)


def _comp(name, part_path, config=None):
    return SimpleNamespace(name=name, link_name=name, part_path=part_path,
                           configuration=config, is_subassembly=False,
                           mesh_file=None)


def _cache(meshes, name, source, config=None):
    """A cached ``<name>.glb`` made at MESH from ``source`` @ ``config``."""
    cached = _file(meshes / f"{name}.glb", MESH)
    _manifest_record(str(meshes), cached, source, config, textures=[])
    return cached


class _SolidWorks:
    """Stands in for SolidWorks: records which files it was asked to export."""

    def __init__(self, monkeypatch):
        self.asked = []

        def by_opening(app, path, out, config=None, why=None):
            self.asked.append(path)
            with open(out, "wb") as f:
                f.write(b"y" * _MIN_MESH_BYTES)
            return True

        def save(md, out):
            self.asked.append(md.path)
            with open(out, "wb") as f:
                f.write(b"y" * _MIN_MESH_BYTES)
            return True

        monkeypatch.setattr(mesh_mod, "_export_by_opening", by_opening)
        monkeypatch.setattr(mesh_mod, "_save_3dxml", save)
        real = mesh_mod.mesh_out_path
        monkeypatch.setattr(mesh_mod, "mesh_out_path",
                            lambda d, base, ext=".glb": real(d, base, ".glb"))


_NO_LIVE = SimpleNamespace(GetComponents=lambda top: [])


@pytest.fixture
def cad(tmp_path):
    """vendor_a/plate.SLDPRT, whose mesh is cached as ``plate``, and
    vendor_b/plate.SLDPRT, another file of the same name."""
    meshes = tmp_path / "pkg" / "meshes"
    meshes.mkdir(parents=True)
    a = _file(tmp_path / "cad" / "vendor_a" / "plate.SLDPRT", OLD)
    b = tmp_path / "cad" / "vendor_b" / "plate.SLDPRT"
    return SimpleNamespace(root=tmp_path, meshes=meshes, a=a, b=b)


@pytest.mark.parametrize("mtime", [OLD, NEW], ids=["older", "newer"])
def test_top_level_part_swapped_for_another_file(cad, monkeypatch, mtime):
    _cache(cad.meshes, "plate", cad.a)
    b = _file(cad.b, mtime)
    sw = _SolidWorks(monkeypatch)
    comp = _comp("plate", b)
    export_meshes(None, _NO_LIVE, [comp], str(cad.meshes), by_path={})
    assert sw.asked == [b]
    assert comp.mesh_file == "meshes/plate.glb"
    # the new mesh is recorded as vendor_b's, so the next run reuses it
    sw.asked.clear()
    export_meshes(None, _NO_LIVE, [_comp("plate", b)], str(cad.meshes),
                  by_path={})
    assert sw.asked == []


def test_the_same_file_again_is_reused(cad, monkeypatch):
    _cache(cad.meshes, "plate", cad.a)
    sw = _SolidWorks(monkeypatch)
    comp = _comp("plate", cad.a)
    export_meshes(None, _NO_LIVE, [comp], str(cad.meshes), by_path={})
    assert sw.asked == []
    assert comp.mesh_file == "meshes/plate.glb"


def test_the_same_file_written_another_way_is_reused(cad, monkeypatch):
    # recorded in upper case with backslashes: on Windows the same file
    _cache(cad.meshes, "plate", cad.a.upper().replace("/", "\\"))
    sw = _SolidWorks(monkeypatch)
    export_meshes(None, _NO_LIVE, [_comp("plate", cad.a)], str(cad.meshes),
                  by_path={})
    assert sw.asked == []


def test_another_configuration_is_exported(cad, monkeypatch):
    _cache(cad.meshes, "plate", cad.a, "long")
    sw = _SolidWorks(monkeypatch)
    export_meshes(None, _NO_LIVE, [_comp("plate", cad.a, "short")],
                  str(cad.meshes), by_path={})
    assert sw.asked == [cad.a]


def test_a_part_used_twice_is_exported_once(cad, monkeypatch):
    _cache(cad.meshes, "plate", cad.a)
    b = _file(cad.b, OLD)
    sw = _SolidWorks(monkeypatch)
    one, two = _comp("plate", b), _comp("plate_2", b)
    export_meshes(None, _NO_LIVE, [one, two], str(cad.meshes), by_path={})
    assert sw.asked == [b]
    assert one.mesh_file == two.mesh_file == "meshes/plate.glb"


def test_a_moved_cad_folder_exports_again(cad, monkeypatch):
    _cache(cad.meshes, "plate", cad.a)
    moved = _file(cad.root / "copy" / "vendor_a" / "plate.SLDPRT", OLD)
    sw = _SolidWorks(monkeypatch)
    export_meshes(None, _NO_LIVE, [_comp("plate", moved)], str(cad.meshes),
                  by_path={})
    assert sw.asked == [moved]


def test_a_record_without_source_is_not_reused(cad):
    cached = _cache(cad.meshes, "plate", cad.a)
    man = cad.meshes / mesh_mod._CACHE_MANIFEST
    data = json.loads(man.read_text(encoding="utf-8"))
    del data["plate.glb"]["source"]
    man.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    assert not _cache_reusable(str(cad.meshes), cached, cad.a, None)


def test_a_sub_assembly_child_swapped_for_another_file(cad, monkeypatch):
    arm = _file(cad.root / "cad" / "arm.SLDASM", OLD)
    b = _file(cad.b, OLD)
    _cache(cad.meshes, "arm__plate", cad.a)
    subgraphs = {arm: ([_comp("plate", b)], [], None)}
    sw = _SolidWorks(monkeypatch)
    export_subgraph_meshes(None, subgraphs, str(cad.meshes),
                           sources=CadSources(subgraphs))
    assert sw.asked == [b]
    sw.asked.clear()
    subgraphs = {arm: ([_comp("plate", b)], [], None)}
    export_subgraph_meshes(None, subgraphs, str(cad.meshes),
                           sources=CadSources(subgraphs))
    assert sw.asked == []


def test_export_part_mesh_asks_the_same_rule(cad, monkeypatch):
    _cache(cad.meshes, "plate", cad.a, "Default")
    b = _file(cad.b, OLD)
    sw = _SolidWorks(monkeypatch)
    # export_part_mesh writes <link>.3dxml; cache that name instead
    os.replace(cad.meshes / "plate.glb", cad.meshes / "plate.3dxml")
    _manifest_record(str(cad.meshes), str(cad.meshes / "plate.3dxml"), cad.a,
                     "Default", textures=[])
    monkeypatch.setattr(mesh_mod, "mesh_out_path",
                        lambda d, base, ext=".3dxml":
                        os.path.join(d, base + ".3dxml"))
    os.utime(cad.meshes / "plate.3dxml", (MESH, MESH))
    assert export_part_mesh(SimpleNamespace(path=cad.a),
                            _comp("plate", cad.a, "Default"),
                            str(cad.meshes)) == 1
    assert sw.asked == []
    assert export_part_mesh(SimpleNamespace(path=b),
                            _comp("plate", b, "Default"),
                            str(cad.meshes)) == 1
    assert sw.asked == [b]


def test_only_the_one_rule_reads_the_cache_record():
    """The checks of a cached mesh's record are asked only by
    ``_cache_reusable``; an exporter that asks them itself may leave one out."""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(mesh_mod))
    parts = {"_cache_holds_source", "_cache_holds_config",
             "_cache_textures_unchanged"}
    callers = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for node in ast.walk(fn):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id in parts):
                    callers.add(fn.name)
    assert callers == {"_cache_reusable"}
