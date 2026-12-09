"""Add-port (dummy_link) editor support: the +Z->rpy helper shared with the
root-align endpoint, and the joints.yaml list edits that append/remove
a ``ports:`` entry round-trip (the joints list survives, the emptied key is
dropped)."""
import numpy as np
import yaml


def test_zdir_to_rpy_points_local_z_along_zdir():
    from skrobot.coordinates.math import rpy2homogeneous

    from sw2robot.editor import webserver as w
    for zdir in ([0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, -1], [1, 1, 1]):
        rpy = w._zdir_to_rpy(zdir)
        got = rpy2homogeneous(*rpy)[:3, :3] @ np.array([0.0, 0.0, 1.0])
        want = np.asarray(zdir, float)
        want = want / np.linalg.norm(want)
        assert np.allclose(got, want, atol=1e-6), (zdir, rpy, got)
    # the +Z-aligned case is the identity (no surprise yaw)
    assert np.allclose(w._zdir_to_rpy([0, 0, 1]), [0, 0, 0], atol=1e-9)


def test_zdir_to_rpy_near_antiparallel_is_stable():
    """A normal pointing (almost) along -Z must not blow up 1/(1+c)."""
    from skrobot.coordinates.math import rpy2homogeneous

    from sw2robot.editor import webserver as w
    for zdir in ([0, 0, -1], [1e-9, 0, -1], [0, -1e-8, -1]):
        rpy = w._zdir_to_rpy(zdir)
        got = rpy2homogeneous(*rpy)[:3, :3] @ np.array([0.0, 0.0, 1.0])
        assert np.all(np.isfinite(got))
        assert got[2] < -0.999, (zdir, rpy, got)     # local +Z points down


def _port(parent, xyz, rpy=(0, 0, 0)):
    """A ``ports:`` item as /api/add_port writes it."""
    from sw2robot.exporter.jointsdoc import Flow
    return {"parent": parent, "xyz": Flow(list(xyz)), "rpy": Flow(list(rpy))}


def test_append_list_item_creates_and_extends_ports():
    from sw2robot.editor import webserver as w
    base = ("base: foo\njoints:\n  - parent: a\n    child: b\n    type: fixed\n")
    doc = w._parse_doc(base)
    doc.append_list_item("ports", _port("b", [0, 0, 0.01]))
    t1 = doc.text
    assert t1 == base + "ports:\n  - parent: b\n    xyz: [0, 0, 0.01]\n" \
        "    rpy: [0, 0, 0]\n"
    # the existing joints list / scalars are untouched
    d1 = yaml.safe_load(t1)
    assert d1["base"] == "foo" and len(d1["joints"]) == 1
    # a second add appends, it does not replace
    doc.append_list_item("ports", _port("a", [1, 2, 3]))
    d2 = yaml.safe_load(doc.text)
    assert len(d2["ports"]) == 2 and d2["ports"][1]["parent"] == "a"
    # a hand-written flow-style list takes the item too
    doc = w._parse_doc(base + "ports: [{parent: a}]\n")
    doc.append_list_item("ports", _port("b", [0, 0, 1]))
    assert doc.text == base + ("ports: [{parent: a}, {parent: b, "
                               "xyz: [0, 0, 1], rpy: [0, 0, 0]}]\n")


def test_append_list_item_when_no_trailing_newline():
    from sw2robot.editor import webserver as w
    doc = w._parse_doc("base: foo")
    doc.append_list_item("ports", {"parent": "b"})
    assert yaml.safe_load(doc.text) == {"base": "foo",
                                        "ports": [{"parent": "b"}]}


def test_remove_list_item_drops_one_and_clears_empty_block():
    from sw2robot.editor import webserver as w
    t = ("base: foo\nports:\n  - parent: a\n    xyz: [1, 2, 3]\n"
         "  - parent: b\n    xyz: [4, 5, 6]\njoints:\n  - parent: a\n"
         "    child: b\n")
    doc = w._parse_doc(t)
    assert doc.remove_list_item("ports", 0)
    assert doc.text == t.replace("  - parent: a\n    xyz: [1, 2, 3]\n", "")
    # removing the last item drops the whole ports: block
    assert doc.remove_list_item("ports", 0)
    d2 = yaml.safe_load(doc.text)
    assert "ports" not in d2 and d2["base"] == "foo" and d2["joints"]
    # out-of-range index is a no-op
    doc = w._parse_doc(t)
    assert not doc.remove_list_item("ports", 9) and doc.text == t
