"""A setting on a mirrored copy of a link a variant splits.

The normal build keeps the ``hand-1`` sub-assembly (``plate`` + ``pin``,
welded) whole as one link, which the SW2URDF add-in names ``gripper``;
``mirror_limbs:`` copies the ``arm`` limb, gripper included, as
``mirrored_arm`` / ``mirrored_gripper``.  A variant that expands ``hand-1``
splits ``gripper`` over its parts (``hand_1__plate_1`` ...), and its copy
``mirrored_gripper`` over theirs: neither name is a prefix or part of the
names of the links it is split over.  A port on either is told apart by the same
code: the variant refuses it naming the parts, the editor's sub-assembly
view stays open and reports it, in whichever order the edits came.  The
per-link sections on the copy reach the variant's own check too.
"""
import contextlib
import io
import json
import urllib.error
import urllib.request

import pytest
import yaml
from test_classify_geo import Z, coinc_planes, conc, dup
from test_expand import _comp, _edge, _sw2urdf_link

from sw2robot.exporter.state import GraphState, SubGraph

SUB = "X:/fake/hand.SLDASM"
NAME = "t"


def _hinge(a, b, p, owners):
    edge = _edge(a, b, dup(conc(p, Z), coinc_planes(p, Z)))
    for g in edge.mates:
        g.owners = list(owners)
    return edge


def _graph():
    pin_at = (0.21, 0.0, 0.1)
    weld = conc(pin_at, Z)
    weld["radii"] = [0.0015, 0.0015]
    plate = _comp("plate-1", "plate_1", path="X:/fake/plate.SLDPRT")
    plate.fixed = True
    sub = SubGraph(
        components=[_comp("pin-1", "pin_1", xyz=pin_at,
                          path="X:/fake/pin.SLDPRT"), plate],
        edges=[_edge("pin-1", "plate-1", dup(weld, coinc_planes(pin_at, Z)))],
        ground=["plate-1"])
    base = _comp("base-1", "base_1", path="X:/fake/base.SLDPRT")
    base.fixed = True
    arm = _comp("arm-1", "arm_1", xyz=(0.1, 0.05, 0.1),
                path="X:/fake/arm.SLDPRT")
    hand = _comp("hand-1", "hand_1", xyz=(0.2, 0.05, 0.1), sub=True,
                 path=SUB)
    return GraphState(
        robot_name=NAME, source_assembly=f"{NAME}.SLDASM",
        components=[base, arm, hand],
        edges=[_hinge("base-1", "arm-1", [0.1, 0.05, 0.1],
                      ["base-1", "arm-1"]),
               _hinge("arm-1", "hand-1", [0.2, 0.05, 0.1],
                      ["arm-1", "hand-1/plate-1"])],
        ground=["base-1"], subassemblies={SUB: sub},
        # the add-in names the links: the hand's link is no prefix of the
        # link keys its expanded parts get
        sw2urdf_config_xml=_sw2urdf_link("base", [f"base-1@{NAME}"], children=[
            _sw2urdf_link("arm", [f"arm-1@{NAME}"], joint=(
                "arm_joint", "fixed", None, None), children=[
                _sw2urdf_link("gripper", [f"hand-1@{NAME}"], joint=(
                    "gripper_joint", "fixed", None, None))])]))


MIRROR = [{"root": "arm", "plane": "xz", "prefix": "mirrored_"}]
VARIANT = {"open": {"subassemblies": {"hand-1": "expand"}}}


def _config(**extra):
    return {"base": "base", "mirror_limbs": MIRROR, "variants": VARIANT,
            **extra}


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


@pytest.mark.parametrize("link, parts", [
    ("gripper", ["hand_1__pin_1", "hand_1__plate_1"]),
    ("mirrored_gripper", ["mirrored_hand_1__pin_1",
                         "mirrored_hand_1__plate_1"]),
])
def test_variant_refuses_a_port_on_a_split_link_naming_its_parts(
        tmp_path, link, parts):
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.pipeline import variant_output
    from sw2robot.exporter.variant import VariantError

    graph = _graph()
    cfg = _config(ports=[{"parent": link, "xyz": [0, 0, 0.01]}])
    # the robot itself has the port where the config puts it
    normal = _quiet(build_model, graph, config=cfg,
                    meshes_dir=str(tmp_path))
    assert [p.parent_link for p in normal.ports][:1] == [link]
    with pytest.raises(VariantError) as e:
        _quiet(variant_output, graph, cfg, "open",
               meshes_dir=str(tmp_path))
    assert f"is on {link!r}, which this variant splits over {parts}" \
        in str(e.value)
    # the editor's preview collects it as an issue instead
    out = _quiet(variant_output, graph, cfg, "open",
                 meshes_dir=str(tmp_path), collect=True)
    assert [i["code"] for i in out.plan.issues] == ["port"]
    assert str(parts) in out.plan.issues[0]["message"]


@pytest.mark.parametrize("section, value", [
    ("mass_only", ["mirrored_gripper"]),
    ("frame_only", ["mirrored_gripper"]),
    ("masses", {"mirrored_gripper": 0.5}),
])
def test_a_link_setting_on_a_split_copy_reaches_the_variant_check(
        tmp_path, section, value):
    """The expanded build leaves it to the variant, which checks it against
    the normal build, as it does for the link the copy was made from."""
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.pipeline import variant_output
    from sw2robot.exporter.variant import VariantError

    graph = _graph()
    cfg = _config(**{section: value})
    _quiet(build_model, graph, config=cfg, meshes_dir=str(tmp_path))
    with pytest.raises(VariantError) as e:
        _quiet(variant_output, graph, cfg, "open", meshes_dir=str(tmp_path))
    assert f"{section}: 'mirrored_gripper' names a link of the normal build" \
        in str(e.value)


def test_a_misspelt_mirrored_name_is_still_refused(tmp_path):
    from sw2robot.exporter.jointcfg import ConfigError
    from sw2robot.exporter.model import build_model

    cfg = _config(mass_only=["mirrored_gripepr"])
    with pytest.raises(ConfigError, match="names no link and no part"):
        _quiet(build_model, _graph(), config=cfg, meshes_dir=str(tmp_path))


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _get(base, path):
    try:
        with urllib.request.urlopen(base + path) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.mark.parametrize("port_first", [True, False])
@pytest.mark.parametrize("link", ["gripper", "mirrored_gripper"])
def test_subassembly_view_reports_a_port_on_a_split_link(tmp_path, link,
                                                         port_first):
    pytest.importorskip("skrobot")
    from test_issue_steps_variant_preview import _editor

    from sw2robot.exporter.export import build

    pkg = tmp_path / NAME
    pkg.mkdir()
    _graph().save(str(pkg / "graph.json"))
    _quiet(build, str(pkg))
    (yml,) = pkg.glob("*.joints.yaml")
    cfg = yaml.safe_load(yml.read_text())
    cfg["base"] = "base"
    cfg["mirror_limbs"] = MIRROR
    with open(yml, "w", newline="\n") as f:
        f.write(yaml.safe_dump(cfg, sort_keys=False))
    _quiet(build, str(pkg), config_path=str(yml), check_geometry=False)

    with _editor(pkg) as base:
        def port():
            st, out = _post(base, "/api/add_port", {
                "link": link, "xyz": [0, 0, 0.01], "zdir": [0, 0, 1]})
            assert st == 200, out

        def expand():
            st, out = _post(base, "/api/set_subassembly_mode", {
                "name": "hand-1", "mode": "expand", "variant": "open"})
            assert st == 200, out

        for step in ((port, expand) if port_first else (expand, port)):
            step()
        st, view = _get(base, "/api/subassemblies?variant=open")
        assert st == 200, view
        issues = view["validation"]["issues"]
        assert [i["code"] for i in issues] == ["port"], issues
        assert f"is on {link!r}, which this variant splits" \
            in issues[0]["message"]
        # the panel can undo the expansion
        st, out = _post(base, "/api/set_subassembly_mode", {
            "name": "hand-1", "mode": "auto", "variant": "open"})
        assert st == 200, out
