"""Read every written mesh back and check it survived the round trip.

The export hands geometry to a third-party loader and never looks at it again,
so anything the loader drops or merges ships into the URDF silently.  That is
how two configuration variants of one part came to be collapsed into a single
shape, drawn superimposed, with the part COUNT still correct -- nothing in the
pipeline was in a position to notice.  Comparing what the file declares against
what the loader returns catches that whole class, not just the known cause.
"""
import zipfile

import pytest

from sw2robot.exporter.mesh import _declared_counts, verify_mesh, verify_meshes

MANIFEST = b'<Manifest><Root>NameSetTree.3dxml</Root></Manifest>'


def _doc(refs, reps, instances):
    """refs: [(id, name)]; reps: [ref_id owning geometry];
    instances: [ref_id being instanced]."""
    out = [b'<Model_3dxml xmlns="http://www.3ds.com/xsd/3DXML">']
    for i, n in refs:
        out.append(b'<Reference3D id="%d" name="%s"/>' % (i, n))
    for r in reps:
        out.append(b'<InstanceRep><IsAggregatedBy>%d</IsAggregatedBy>'
                   b'<IsInstanceOf>99</IsInstanceOf></InstanceRep>' % r)
    for r in instances:
        out.append(b'<Instance3D name="x-1"><IsInstanceOf>%d</IsInstanceOf>'
                   b'</Instance3D>' % r)
    out.append(b'</Model_3dxml>')
    return b"".join(out)


def _make(tmp_path, tree, name="m.3dxml"):
    p = tmp_path / name
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("Manifest.xml", MANIFEST)
        z.writestr("NameSetTree.3dxml", tree)
    return p


def test_declared_counts_ignores_subassembly_nodes(tmp_path):
    # ref 1 is a sub-assembly (no InstanceRep) -- it draws nothing itself and
    # must not be counted as a shape
    p = _make(tmp_path, _doc(refs=[(1, b"asm"), (2, b"part")],
                             reps=[2], instances=[1, 2, 2]))
    assert _declared_counts(str(p)) == (1, 2)


def test_two_configs_of_one_part_count_as_two_shapes(tmp_path):
    p = _make(tmp_path, _doc(refs=[(1, b"D"), (2, b"D")],
                             reps=[1, 2], instances=[1, 2]))
    assert _declared_counts(str(p)) == (2, 2)


def test_a_loader_that_merges_two_shapes_is_reported(tmp_path, monkeypatch):
    # the bug as it happened: 2 declared shapes, 1 returned
    p = _make(tmp_path, _doc(refs=[(1, b"D"), (2, b"D")],
                             reps=[1, 2], instances=[1, 2]))
    _fake_loader(monkeypatch, geometries=1, nodes=2)
    msg = verify_mesh(str(p))
    assert msg and "declares 2 shape(s) but reads back as 1" in msg
    assert "merged or dropped" in msg


def test_a_loader_that_drops_an_instance_is_reported(tmp_path, monkeypatch):
    p = _make(tmp_path, _doc(refs=[(1, b"a")], reps=[1], instances=[1, 1, 1]))
    _fake_loader(monkeypatch, geometries=1, nodes=2)
    assert "declares 3 instance(s) but reads back as 2" in verify_mesh(str(p))


def test_a_single_part_export_is_not_a_false_alarm(tmp_path, monkeypatch):
    # a lone .SLDPRT has no Instance3D at all -- the root reference IS the
    # geometry -- yet the loader still yields one node.  Flagging that would
    # bury the real complaints under one per part file.
    p = _make(tmp_path, _doc(refs=[(1, b"part")], reps=[1], instances=[]))
    _fake_loader(monkeypatch, geometries=1, nodes=1)
    assert verify_mesh(str(p)) is None


def test_a_faithful_read_is_silent(tmp_path, monkeypatch):
    p = _make(tmp_path, _doc(refs=[(1, b"a"), (2, b"b")],
                             reps=[1, 2], instances=[1, 2, 2]))
    _fake_loader(monkeypatch, geometries=2, nodes=3)
    assert verify_mesh(str(p)) is None


def test_an_unreadable_mesh_is_reported_not_raised(tmp_path, monkeypatch):
    p = _make(tmp_path, _doc(refs=[(1, b"a")], reps=[1], instances=[1]))

    class Boom:
        @staticmethod
        def load(_):
            raise RuntimeError("nope")

    monkeypatch.setitem(__import__("sys").modules, "trimesh", Boom)
    assert "could not be read back" in verify_mesh(str(p))


def test_a_non_3dxml_file_is_skipped(tmp_path):
    p = tmp_path / "plain.3dxml"
    p.write_bytes(b"not a zip")
    assert _declared_counts(str(p)) is None
    assert verify_mesh(str(p)) is None      # nothing to check, not a failure


def test_verify_meshes_collects_every_complaint(tmp_path, monkeypatch):
    good = _make(tmp_path, _doc(refs=[(1, b"a")], reps=[1], instances=[1]),
                 name="good.3dxml")
    bad = _make(tmp_path, _doc(refs=[(1, b"D"), (2, b"D")],
                               reps=[1, 2], instances=[1, 2]),
                name="bad.3dxml")
    _fake_loader(monkeypatch, geometries=1, nodes=1)
    said = []
    problems = verify_meshes([str(good), str(bad)], say=said.append)
    assert len(problems) == 1 and "bad.3dxml" in problems[0]
    assert said and "1 PROBLEM" in said[0]


NS = (b'xmlns="http://www.3ds.com/xsd/3DXML" '
      b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"')

TRIANGLE_REP = (
    b'<XMLRepresentation ' + NS + b'><Root xsi:type="BagRepType">'
    b'<Rep xsi:type="PolygonalRepType"><Faces><Face triangles="0 1 2"/>'
    b'</Faces><VertexBuffer><Positions>0 0 0,1 0 0,0 1 0</Positions>'
    b'<Normals>0 0 1,0 0 1,0 0 1</Normals></VertexBuffer></Rep>'
    b'</Root></XMLRepresentation>')


def _nested(parts, sub_children, top_children):
    """A real, loadable 3DXML: root assembly ``top`` (id 1) holding a
    sub-assembly ``sub`` (id 2) instanced TWICE, plus loose parts.

    parts: [(ref_id, name)] -- each gets its own tessellation;
    sub_children / top_children: [ref_id] placed under sub / top."""
    out = [b'<Model_3dxml ' + NS + b'><ProductStructure root="1">',
           b'<Reference3D xsi:type="Reference3DType" id="1" name="top"/>',
           b'<Reference3D xsi:type="Reference3DType" id="2" name="sub"/>']
    next_id = 100
    for ref, name in parts:
        rep = ref + 50
        out.append(b'<Reference3D xsi:type="Reference3DType" id="%d" '
                   b'name="%s"/>' % (ref, name))
        out.append(b'<ReferenceRep xsi:type="ReferenceRepType" id="%d" '
                   b'name="%s" format="TESSELLATED" version="1.2" '
                   b'associatedFile="urn:3DXML:r%d.3DRep"/>' % (rep, name, ref))
        out.append(b'<InstanceRep xsi:type="InstanceRepType" id="%d">'
                   b'<IsAggregatedBy>%d</IsAggregatedBy>'
                   b'<IsInstanceOf>%d</IsInstanceOf></InstanceRep>'
                   % (next_id, ref, rep))
        next_id += 1

    def inst(parent, child, x):
        nonlocal next_id
        out.append(b'<Instance3D xsi:type="Instance3DType" id="%d" '
                   b'name="i%d"><IsAggregatedBy>%d</IsAggregatedBy>'
                   b'<IsInstanceOf>%d</IsInstanceOf>'
                   b'<RelativeMatrix>1 0 0 0 1 0 0 0 1 %d 0 0</RelativeMatrix>'
                   b'</Instance3D>' % (next_id, next_id, parent, child, x))
        next_id += 1

    inst(1, 2, 0)
    inst(1, 2, 10)                      # the sub-assembly, placed twice
    for i, ref in enumerate(sub_children):
        inst(2, ref, i)
    for i, ref in enumerate(top_children):
        inst(1, ref, 20 + i)
    out.append(b'</ProductStructure></Model_3dxml>')
    return b"".join(out), [ref for ref, _ in parts]


def _make_nested(tmp_path, parts, sub_children, top_children):
    tree, refs = _nested(parts, sub_children, top_children)
    p = tmp_path / "nested.3dxml"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("Manifest.xml", MANIFEST)
        z.writestr("NameSetTree.3dxml", tree)
        for ref in refs:
            z.writestr("r%d.3DRep" % ref, TRIANGLE_REP)
    return p


def test_a_twice_instanced_subassembly_is_not_a_false_alarm(tmp_path):
    # sub = 1 A + 2 B, placed twice, plus 1 loose A under top: 4 Instance3D
    # elements point at geometry, but they expand to 2 * 3 + 1 = 7 placements.
    # The loader reading 7 is correct; counting elements said "4" and
    # reported placements as lost.
    trimesh = pytest.importorskip("trimesh")
    p = _make_nested(tmp_path, parts=[(3, b"A"), (4, b"B")],
                     sub_children=[3, 4, 4], top_children=[3])
    scene = trimesh.load(str(p))
    assert len(scene.graph.nodes_geometry) == 7     # every placement read
    assert _declared_counts(str(p)) == (2, 7)
    assert verify_mesh(str(p)) is None


def test_a_dropped_placement_under_a_repeated_subassembly_is_reported(
        tmp_path, monkeypatch):
    p = _make_nested(tmp_path, parts=[(3, b"A"), (4, b"B")],
                     sub_children=[3, 4, 4], top_children=[3])
    _fake_loader(monkeypatch, geometries=2, nodes=6)
    assert "declares 7 instance(s) but reads back as 6" in verify_mesh(str(p))


def test_collapsed_variants_inside_a_repeated_subassembly_are_reported(
        tmp_path):
    # two configurations of one part share the name "D": the real loader
    # merges them into one shape -- the case this check exists for
    pytest.importorskip("trimesh")
    p = _make_nested(tmp_path, parts=[(3, b"D"), (4, b"D")],
                     sub_children=[3, 4], top_children=[])
    msg = verify_mesh(str(p))
    assert msg and "declares 2 shape(s) but reads back as 1" in msg


def _fake_loader(monkeypatch, geometries, nodes):
    """Stand in for trimesh so the check is tested, not the CAD reader."""
    class Graph:
        def __init__(self):
            self.nodes_geometry = ["n"] * nodes

    class Scene:
        def __init__(self):
            self.geometry = {str(i): None for i in range(geometries)}
            self.graph = Graph()

    class Fake:
        @staticmethod
        def load(_):
            return Scene()

    monkeypatch.setitem(__import__("sys").modules, "trimesh", Fake)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
