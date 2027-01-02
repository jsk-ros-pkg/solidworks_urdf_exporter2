"""export_subgraph_meshes reports each part, and a cancel stops it.

The editor shows "exporting mesh i/n: <part>" and notices Stop only inside the
``progress`` callback.  The sub-assembly mesh loop had none, so the page stood
still and Stop waited for the last part.  SolidWorks is a stand-in that writes
the part path into the mesh.
"""
import os
import types

import pytest

import sw2robot.exporter.mesh as mesh_mod
from sw2robot.exporter.mesh import _MIN_MESH_BYTES, export_subgraph_meshes


class _Cancelled(Exception):
    pass


def _part(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    os.utime(path, (1_000_000_000, 1_000_000_000))
    return str(path)


def _comp(link_name, part_path):
    return types.SimpleNamespace(name=link_name, link_name=link_name,
                                 part_path=part_path, configuration=None,
                                 is_subassembly=False, mesh_file=None)


@pytest.fixture
def opened(monkeypatch):
    calls = []

    def _fake(app, path, out, config=None, **_kw):
        calls.append(path)
        body = (str(path) + "\n").encode("utf-8")
        with open(out, "wb") as f:
            f.write(body + b"x" * max(0, _MIN_MESH_BYTES - len(body)))
        return True

    monkeypatch.setattr(mesh_mod, "_export_by_opening", _fake)
    return calls


def _subgraphs(tmp_path):
    base, arm, plate = (_part(tmp_path / f"{n}.SLDPRT")
                        for n in ("base", "arm", "plate"))
    # `plate` is in both sub-assemblies: one mesh, two parts counted
    return {str(tmp_path / "left.SLDASM"): ([_comp("base", base),
                                             _comp("plate", plate)], {}, "base"),
            str(tmp_path / "right.SLDASM"): ([_comp("arm", arm),
                                              _comp("plate", plate)], {}, "arm")}


def test_progress_counts_every_part_to_the_total(tmp_path, opened):
    seen = []
    export_subgraph_meshes(None, _subgraphs(tmp_path),
                           str(tmp_path / "meshes"), by_path={},
                           progress=lambda *a: seen.append(a))
    assert seen == [(1, 4, "base"), (2, 4, "plate"),
                    (3, 4, "arm"), (4, 4, "plate")]
    assert len(opened) == 3


def test_progress_counts_cached_meshes_too(tmp_path, opened):
    meshes = str(tmp_path / "meshes")
    export_subgraph_meshes(None, _subgraphs(tmp_path), meshes, by_path={})
    opened.clear()
    seen = []
    export_subgraph_meshes(None, _subgraphs(tmp_path), meshes, by_path={},
                           progress=lambda *a: seen.append(a))
    assert [a[:2] for a in seen] == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert opened == []


def test_cancel_in_progress_stops_before_the_next_part(tmp_path, opened):
    def progress(done, total, name):
        if done == 2:
            raise _Cancelled

    with pytest.raises(_Cancelled):
        export_subgraph_meshes(None, _subgraphs(tmp_path),
                               str(tmp_path / "meshes"), by_path={},
                               progress=progress)
    assert [os.path.basename(p) for p in opened] == ["base.SLDPRT"]
