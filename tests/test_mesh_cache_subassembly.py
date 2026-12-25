"""A cached mesh of a sub-assembly is as old as the newest file below it.

Saving a part inside a sub-assembly leaves the ``.SLDASM`` as it was.  When
the mesh cache compared the mesh with that one file only, a second
extraction into the same package kept the sub-assembly's old shape while its
mass was read anew.  The tree the extraction read (``subgraphs``) names the
files below; :class:`CadSources` gives them, each mtime read once.
"""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh

from sw2robot.exporter import mesh as mesh_mod
from sw2robot.exporter.limb_mirror import mirror_mesh_file
from sw2robot.exporter.mesh import (
    _MIN_MESH_BYTES,
    CadSources,
    _cache_is_fresh,
    _manifest_record,
    export_meshes,
    export_subgraph_meshes,
)

OLD, MESH, NEW = 1000, 2000, 3000


def _file(path, mtime):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * _MIN_MESH_BYTES)
    os.utime(path, (mtime, mtime))
    return str(path)


def _comp(name, part_path, sub=False):
    return SimpleNamespace(name=name, link_name=name, part_path=part_path,
                           configuration=None, is_subassembly=sub,
                           mesh_file=None)


class _Tree:
    """cad/base: arm.SLDASM (plate.SLDPRT, cover kept inside arm,
    wrist.SLDASM (pin.SLDPRT)), and an unrelated other.SLDPRT."""

    def __init__(self, root):
        cad = root / "cad"
        # written with a backslash, as SolidWorks names a component kept
        # inside its parent (``arm.SLDASM\\IC~~\\cover``): on Windows the
        # same file as cad/arm.SLDASM, elsewhere one file name in ``root``
        self.arm = _file(Path(str(cad) + "\\arm.SLDASM"), OLD)
        self.plate = _file(cad / "plate.SLDPRT", OLD)
        self.wrist = _file(Path(str(cad) + "\\wrist.SLDASM"), OLD)
        self.pin = _file(cad / "pin.SLDPRT", OLD)
        self.other = _file(cad / "other.SLDPRT", OLD)
        self.cover = self.arm + "\\IC~~\\cover.SLDPRT"
        self.subgraphs = {
            self.arm: ([_comp("plate", self.plate), _comp("cover", self.cover),
                        _comp("wrist", self.wrist, sub=True)], [], None),
            self.wrist: ([_comp("pin", self.pin)], [], None),
        }
        self.meshes = root / "pkg" / "meshes"
        self.meshes.mkdir(parents=True)
        self.cached = str(self.meshes / "arm.glb")
        _box(self.cached, 1.0)
        os.utime(self.cached, (MESH, MESH))
        _manifest_record(str(self.meshes), self.cached, self.arm, None,
                         textures=[])

    def fresh(self):
        return _cache_is_fresh(self.cached, self.arm, CadSources(self.subgraphs))


def _box(path, size):
    box = trimesh.creation.box(extents=(size, 0.5, 0.25)).subdivide().subdivide()
    box.export(path, file_type="glb")


def test_a_part_one_level_down_saved_again(tmp_path):
    t = _Tree(tmp_path)
    os.utime(t.plate, (NEW, NEW))
    assert t.fresh() is False


def test_a_part_two_levels_down_saved_again(tmp_path):
    t = _Tree(tmp_path)
    os.utime(t.pin, (NEW, NEW))
    assert t.fresh() is False


def test_a_nested_part_kept_inside_its_parent(tmp_path):
    # cover is saved in arm.SLDASM itself; wrist's own embedded parts in
    # wrist.SLDASM -- saving that file must count too
    t = _Tree(tmp_path)
    t.subgraphs[t.wrist][0].append(_comp("clip", t.wrist + "\\IC~~\\clip.SLDPRT"))
    os.utime(t.wrist, (NEW, NEW))
    assert t.fresh() is False


def test_nothing_changed_or_an_unrelated_part_changed(tmp_path):
    t = _Tree(tmp_path)
    assert t.fresh() is True
    os.utime(t.other, (NEW, NEW))
    assert t.fresh() is True


def test_a_missing_file_below_does_not_force_an_export(tmp_path):
    t = _Tree(tmp_path)
    os.remove(t.pin)
    assert t.fresh() is True


def test_each_mtime_is_read_once(tmp_path, monkeypatch):
    t = _Tree(tmp_path)
    sources = CadSources(t.subgraphs)
    reads = []
    real = os.path.getmtime
    monkeypatch.setattr(mesh_mod, "_mtime_or_none",
                        lambda p: reads.append(p) or real(p))
    for _ in range(3):
        assert _cache_is_fresh(t.cached, t.arm, sources) is True
        assert _cache_is_fresh(t.cached, t.wrist, sources) is True
    assert len(reads) == len(set(reads)) == 4   # arm, plate, wrist, pin


class _Exports:
    """Stands in for SolidWorks: an export writes a box ``scale`` long."""

    def __init__(self, monkeypatch, scale):
        self.done = []
        self.scale = scale

        def by_opening(app, path, out, config=None, why=None):
            self.done.append(path)
            _box(out, self.scale)
            return True

        monkeypatch.setattr(mesh_mod, "_export_by_opening", by_opening)
        # the fake writes glb, so name it so
        real = mesh_mod.mesh_out_path
        monkeypatch.setattr(mesh_mod, "mesh_out_path",
                            lambda d, base, ext=".glb": real(d, base, ".glb"))


def _export_top(t, monkeypatch, scale=1.0):
    ex = _Exports(monkeypatch, scale)
    comp = _comp("arm", t.arm, sub=True)
    doc = SimpleNamespace(GetComponents=lambda top: [])
    export_meshes(None, doc, [comp], str(t.meshes), by_path={},
                  sources=CadSources(t.subgraphs))
    return ex, comp


def test_extraction_exports_again_after_a_part_below_changed(tmp_path, monkeypatch):
    t = _Tree(tmp_path)
    os.utime(t.pin, (NEW, NEW))
    ex, comp = _export_top(t, monkeypatch)
    assert ex.done == [t.arm]
    assert comp.mesh_file == "meshes/arm.glb"


def test_extraction_reuses_when_nothing_changed(tmp_path, monkeypatch):
    t = _Tree(tmp_path)
    ex, comp = _export_top(t, monkeypatch)
    assert ex.done == []
    assert comp.mesh_file == "meshes/arm.glb"


def test_subgraph_meshes_see_the_tree_too(tmp_path, monkeypatch):
    # base.SLDASM holds arm; arm's mesh as a child of base is cached
    t = _Tree(tmp_path)
    base = _file(tmp_path / "cad" / "base.SLDASM", OLD)
    subgraphs = dict(t.subgraphs)
    subgraphs[base] = ([_comp("arm", t.arm, sub=True)], [], None)
    cached = str(t.meshes / "base__arm.glb")
    _box(cached, 1.0)
    os.utime(cached, (MESH, MESH))
    _manifest_record(str(t.meshes), cached, t.arm, None, textures=[])
    os.utime(t.plate, (NEW, NEW))
    ex = _Exports(monkeypatch, 1.0)
    export_subgraph_meshes(None, {base: subgraphs[base]}, str(t.meshes),
                           sources=CadSources(subgraphs))
    assert ex.done == [t.arm]


def test_the_mirrored_copy_follows_a_part_saved_below(tmp_path, monkeypatch):
    t = _Tree(tmp_path)
    mirrored = str(t.meshes / "arm_mirrored.glb")
    assert mirror_mesh_file(t.cached, mirrored, (1, -1, 1)) == mirrored
    os.utime(t.cached, (MESH, MESH))
    os.utime(mirrored, (MESH + 1, MESH + 1))
    os.utime(t.plate, (NEW, NEW))         # the part inside arm, scaled 1.2
    _export_top(t, monkeypatch, scale=1.2)
    mirror_mesh_file(t.cached, mirrored, (1, -1, 1))
    extents = trimesh.load(mirrored, force="mesh").extents
    assert np.isclose(extents[0], 1.2)
