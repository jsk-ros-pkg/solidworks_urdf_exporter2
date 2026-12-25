"""Sub-assembly child meshes must get a file name of their own.

export_subgraph_meshes names each child's mesh ``<sub-assembly>__<link>``,
with the sub-assembly part of the name passed through ``safe_name``.  Stems
that sanitize to the same text -- CJK names (all become ``c_``), punctuation
variants (``leg-left`` / ``leg_left``) and the same file name in two folders --
then share one mesh file: the second sub-assembly finds the first one's mesh
at "its" name, the cache accepts it, and its child is drawn with another
part's geometry.

No SolidWorks: the exporter is replaced by a fake that writes the source part
path into the mesh, so a test can tell which part a mesh file came from.
"""
import os
import types

import pytest

import sw2robot.exporter.mesh as mesh_mod
from sw2robot.exporter.mesh import _MIN_MESH_BYTES, export_subgraph_meshes

_PAST = 1_000_000_000  # 2001: older than any mesh the test writes


def _part(path):
    """A real (empty) part file, dated in the past so a cached mesh made
    from it passes the mtime gate on a rerun."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    os.utime(path, (_PAST, _PAST))
    return str(path)


def _comp(link_name, part_path):
    return types.SimpleNamespace(name=link_name, link_name=link_name,
                                 part_path=part_path, configuration=None,
                                 is_subassembly=False, mesh_file=None)


@pytest.fixture
def fake_export(monkeypatch):
    calls = []

    def _fake(app, path, out, config=None, **_kw):
        calls.append((path, out, config))
        body = (str(path) + "\n").encode("utf-8")
        with open(out, "wb") as f:
            f.write(body + b"x" * max(0, _MIN_MESH_BYTES - len(body)))
        return True

    monkeypatch.setattr(mesh_mod, "_export_by_opening", _fake)
    return calls


def _subgraphs(pairs):
    """``[(sub-assembly path, child part path)]`` -> (subgraphs, children)."""
    subgraphs, children = {}, []
    for sub, part in pairs:
        sc = _comp("c_1", part)
        subgraphs[str(sub)] = ([sc], {}, sc.name)
        children.append(sc)
    return subgraphs, children


def _source_of(meshes_dir, mesh_file):
    path = os.path.join(os.path.dirname(meshes_dir), *mesh_file.split("/"))
    assert os.path.exists(path), f"missing mesh {mesh_file}"
    with open(path, "rb") as f:
        return f.readline().decode("utf-8").rstrip("\n")


def _assert_own_meshes(meshes_dir, children):
    files = [sc.mesh_file for sc in children]
    assert all(files), files
    assert len(set(files)) == len(files), \
        f"sub-assembly children share a mesh file: {files}"
    for sc in children:
        assert _source_of(meshes_dir, sc.mesh_file) == sc.part_path, \
            f"{sc.mesh_file} holds another part's geometry"


def _run(tmp_path, pairs):
    meshes_dir = str(tmp_path / "out" / "meshes")
    subgraphs, children = _subgraphs(pairs)
    export_subgraph_meshes(None, subgraphs, meshes_dir, by_path={})
    return meshes_dir, children


def test_cjk_subassembly_names_do_not_share_meshes(tmp_path, fake_export):
    pairs = [(tmp_path / f"{stem}.SLDASM", _part(tmp_path / f"{part}.SLDPRT"))
             for stem, part in (("台車", "p_cart"), ("立柱", "p_mast"),
                                ("推板", "p_plate"))]
    meshes_dir, children = _run(tmp_path, pairs)
    _assert_own_meshes(meshes_dir, children)


def test_punctuation_variants_do_not_collide(tmp_path, fake_export):
    pairs = [(tmp_path / "leg-left.SLDASM", _part(tmp_path / "p_a.SLDPRT")),
             (tmp_path / "leg_left.SLDASM", _part(tmp_path / "p_b.SLDPRT"))]
    meshes_dir, children = _run(tmp_path, pairs)
    _assert_own_meshes(meshes_dir, children)


def test_same_stem_in_different_folders_do_not_collide(tmp_path, fake_export):
    pairs = [(tmp_path / "a" / "arm.SLDASM", _part(tmp_path / "a" / "p.SLDPRT")),
             (tmp_path / "b" / "arm.SLDASM", _part(tmp_path / "b" / "p.SLDPRT"))]
    meshes_dir, children = _run(tmp_path, pairs)
    _assert_own_meshes(meshes_dir, children)


def test_names_are_stable_and_cache_is_reused(tmp_path, fake_export):
    pairs = [(tmp_path / "arm.SLDASM", _part(tmp_path / "p_arm.SLDPRT")),
             (tmp_path / "leg.SLDASM", _part(tmp_path / "p_leg.SLDPRT"))]
    meshes_dir, first = _run(tmp_path, pairs)
    assert len(fake_export) == 2
    fake_export.clear()
    _, second = _run(tmp_path, pairs)
    assert [sc.mesh_file for sc in second] == [sc.mesh_file for sc in first]
    assert fake_export == [], "cached meshes were exported again"


def test_shared_part_exported_once(tmp_path, fake_export):
    part = _part(tmp_path / "shared.SLDPRT")
    pairs = [(tmp_path / "leg-left.SLDASM", part),
             (tmp_path / "leg_left.SLDASM", part)]
    meshes_dir, children = _run(tmp_path, pairs)
    assert len(fake_export) == 1
    assert children[0].mesh_file == children[1].mesh_file
    assert _source_of(meshes_dir, children[0].mesh_file) == part


def test_prefix_keeps_readable_stem(tmp_path, fake_export):
    pairs = [(tmp_path / "Arm_link.SLDASM", _part(tmp_path / "p.SLDPRT"))]
    _, children = _run(tmp_path, pairs)
    assert children[0].mesh_file == "meshes/Arm_link__c_1.3dxml"


def test_distinct_cjk_stems_get_readable_mesh_names(tmp_path, fake_export):
    pairs = [(tmp_path / "立柱.SLDASM", _part(tmp_path / "mast.SLDPRT")),
             (tmp_path / "台車.SLDASM", _part(tmp_path / "cart.SLDPRT"))]
    meshes_dir, children = _run(tmp_path, pairs)
    _assert_own_meshes(meshes_dir, children)
    assert [child.mesh_file for child in children] == [
        "meshes/LiZhu__c_1.3dxml", "meshes/TaiChe__c_1.3dxml"]


@pytest.mark.parametrize(("paths", "stems"), [
    pytest.param(["台車.SLDASM", "臺車.SLDASM"], ["TaiChe", "TaiChe_2"],
                 id="homophones"),
    pytest.param(["a/arm.SLDASM", "b/arm.SLDASM", "c/arm.SLDASM"],
                 ["arm", "arm_2", "arm_3"], id="same-stem"),
    pytest.param(["Arm.SLDASM", "arm.SLDASM"], ["Arm", "arm_2"],
                 id="case-only"),
])
def test_collision_suffixes_follow_path_order(tmp_path, fake_export, paths, stems):
    pairs = [(tmp_path / path, _part(tmp_path / f"part_{i}.SLDPRT"))
             for i, path in enumerate(paths)]
    expected = {str(sub): f"meshes/{stem}__c_1.3dxml"
                for (sub, _), stem in zip(pairs, stems)}

    def exported_names(out_dir, ordered_pairs):
        meshes_dir, children = _run(out_dir, ordered_pairs)
        _assert_own_meshes(meshes_dir, children)
        return {str(sub): child.mesh_file
                for (sub, _), child in zip(ordered_pairs, children)}

    forward = exported_names(tmp_path / "forward", pairs)
    reverse = exported_names(tmp_path / "reverse", list(reversed(pairs)))
    assert forward == reverse == expected
