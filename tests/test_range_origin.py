"""Where a joint's range comes from, and a placeholder range is no stated one.

A hinge or slide with no limit mate has no range in the CAD; URDF still needs
numbers, so the build writes the placeholder of the joint's type
(``joint_types.placeholder_range``).  ``<urdf stem>.links.json`` says per end
where each range comes from, the build's ``joints.yaml`` leaves a placeholder
end out, and the URDF is the same byte for byte when built again from that
``joints.yaml``.
"""
import contextlib
import io
import json
import re

import pytest
from test_carry_mate_limits import _comp, _geo_edge
from test_classify_geo import Y, Z, coinc_planes, conc

from sw2robot.exporter.joint_types import (
    PLACEHOLDER_RANGES,
    placeholder_range,
    range_origin,
)
from sw2robot.exporter.state import DeclaredJoint, GraphState, LimitJoint

ROBOT = "bot"
NONE = {"source": "none"}
CONFIG = {"source": "config"}


def _graph():
    """``arm`` turns on ``base`` with no limit, ``lever`` turns with a limit
    mate, ``plate`` slides on ``base`` with no limit, ``flap`` turns on a
    joint the graph declares with its range."""
    base = _comp("base")
    base.fixed = True
    comps = [base, _comp("arm", (0.1, 0, 0)), _comp("lever", (-0.1, 0, 0)),
             _comp("plate", (0, 0.1, 0.05)), _comp("flap", (0, -0.1, 0))]
    edges = [_geo_edge("base", "arm",
                       [conc([0.1, 0, 0]), coinc_planes([0.1, 0, 0], Z)]),
             _geo_edge("base", "lever",
                       [conc([-0.1, 0, 0]), coinc_planes([-0.1, 0, 0], Z)]),
             _geo_edge("base", "plate",
                       [coinc_planes([0, 0.1, 0.05], Y),
                        coinc_planes([0, 0.1, 0.05], Z)])]
    lj = LimitJoint(a="lever", b="base", type="revolute",
                    axis_point=[-0.1, 0, 0], axis_dir=[0, 0, 1],
                    lower=-0.5, upper=0.7)
    flap = DeclaredJoint(parent="base", child="flap", type="revolute",
                         axis_point=[0, -0.1, 0], axis_dir=[0, 0, 1],
                         lower=-0.3, upper=0.4)
    return GraphState(robot_name=ROBOT, source_assembly=f"{ROBOT}.SLDASM",
                      components=comps, edges=edges, ground=["base"],
                      limit_joints=[lj], joints=[flap])


def _build(pkg, config=None):
    from sw2robot.exporter.export import build

    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(config) if config else None,
              check_geometry=False)
    urdf = (pkg / "urdf" / f"{ROBOT}.urdf").read_bytes()
    table = json.loads((pkg / "urdf" / f"{ROBOT}.links.json")
                       .read_text("utf-8"))
    return urdf, table


@pytest.fixture
def pkg(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "meshes").mkdir(parents=True)
    (pkg / "graph.json").write_text(_graph().model_dump_json(),
                                    encoding="utf-8")
    return pkg


def _by_child(table, child):
    return next(j for j in table["joints"].values() if j["child"] == child)


def _row(yaml_text, child):
    """The text of the ``joints:`` row whose child is ``child``."""
    rows = re.split(r"\n  - ", yaml_text.split("\njoints:\n", 1)[1])
    return next(r for r in rows if re.search(rf"child:\s+{child}\b", r))


def _states_range(row):
    """The row has a ``lower:`` or ``upper:`` key (not in a comment)."""
    return bool(re.search(r"^\s+(lower|upper):", row, re.M))


def _state_end(row, end, value):
    """``row`` with the template's comment of a CAD range end replaced by a
    value, as a person who overrides it writes it."""
    out, n = re.subn(rf"(?m)^    # {end}: .*$", f"    {end}: {value}", row)
    assert n == 1, row
    return out


def _limit(urdf, child):
    import xml.etree.ElementTree as ET

    root = ET.fromstring(urdf)
    j = next(j for j in root.iter("joint")
             if j.find("child").get("link") == child)
    lim = j.find("limit")
    return j.get("type"), float(lim.get("lower")), float(lim.get("upper"))


def test_placeholder_has_one_owner_per_type():
    assert placeholder_range("revolute") == PLACEHOLDER_RANGES["revolute"]
    assert placeholder_range("prismatic") == (-0.05, 0.05)


def test_origins_rows_and_urdf_of_a_first_build_and_a_rebuild(pkg):
    urdf, table = _build(pkg)
    yml = pkg / f"{ROBOT}.joints.yaml"
    text = yml.read_text("utf-8")

    # no range in the CAD: said so, and not written as a stated range
    assert _by_child(table, "arm")["range"] == range_origin("none")
    assert _by_child(table, "plate")["range"] == range_origin("none")
    for child in ("arm", "plate"):
        row = _row(text, child)
        assert not _states_range(row), row
        assert "gives no range" in row, row
    assert _limit(urdf, "plate") == ("prismatic", -0.05, 0.05)
    assert _limit(urdf, "arm")[1:] == placeholder_range("revolute")

    # a limit mate's range is the CAD's: a comment in the row
    lever = _by_child(table, "lever")["range"]
    assert {e["source"] for e in lever.values()} == {"limit_mate"}
    assert not _states_range(_row(text, "lever"))
    assert "# lower: -0.5   # from limit mate" in _row(text, "lever")

    # a declared joint's range is the graph's: a comment too
    assert _by_child(table, "flap")["range"] == range_origin("declared")
    assert not _states_range(_row(text, "flap"))
    assert "# upper: 0.4   # from the joint the CAD declares" in _row(
        text, "flap")

    # built again from the joints.yaml it wrote: the same URDF, the same
    # origins (the placeholder did not become a stated range, and the
    # limit mate's and the declared joint's are read from the CAD again)
    urdf2, table2 = _build(pkg, yml)
    assert urdf2 == urdf
    assert yml.read_text("utf-8") == text
    for child in ("arm", "plate", "lever", "flap"):
        assert _by_child(table2, child)["range"] == \
            _by_child(table, child)["range"], child
    assert lever["lower"] == {"source": "limit_mate", "mate": lever[
        "lower"]["mate"]} and lever["lower"]["mate"]


def test_a_row_value_a_person_changed_is_config_on_that_end_only(pkg):
    _urdf, table = _build(pkg)
    yml = pkg / f"{ROBOT}.joints.yaml"
    mate = _by_child(table, "lever")["range"]["upper"]
    for child, end, value in (("lever", "lower", -0.25),
                              ("flap", "upper", 0.35)):
        text = yml.read_text("utf-8")
        row = _row(text, child)
        with open(yml, "w", encoding="utf-8", newline="\n") as f:
            f.write(text.replace(row, _state_end(row, end, value), 1))
    urdf, table = _build(pkg, yml)
    assert _by_child(table, "lever")["range"] == {"lower": CONFIG,
                                                  "upper": mate}
    assert _by_child(table, "flap")["range"] == {
        "lower": {"source": "declared"}, "upper": CONFIG}
    # the row's value wins, as before
    assert _limit(urdf, "lever")[1:] == (-0.25, 0.7)
    assert _limit(urdf, "flap")[1:] == (-0.3, 0.35)


def test_a_slide_row_without_a_range_gets_the_slide_placeholder(pkg):
    _build(pkg)
    yml = pkg / f"{ROBOT}.joints.yaml"
    # a row a person wrote for the slide, with no range at all
    text = yml.read_text("utf-8")
    assert not _states_range(_row(text, "plate"))
    urdf, _table = _build(pkg, yml)
    assert _limit(urdf, "plate") == ("prismatic", -0.05, 0.05)


def test_one_end_stated_in_the_config(pkg):
    _build(pkg)
    yml = pkg / f"{ROBOT}.joints.yaml"
    text = yml.read_text("utf-8")
    row = _row(text, "arm")
    with open(yml, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace(row, row + "\n    lower: -1.0", 1))
    urdf, table = _build(pkg, yml)
    assert _by_child(table, "arm")["range"] == {"lower": CONFIG,
                                                "upper": NONE}
    assert _limit(urdf, "arm")[1:] == (-1.0, placeholder_range("revolute")[1])

    # one end in the config, the other from the limit mate
    text = yml.read_text("utf-8")
    row = _row(text, "lever")
    kept = _state_end(row, "lower", -0.2)
    with open(yml, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace(row, kept, 1))
    _urdf, table = _build(pkg, yml)
    lever = _by_child(table, "lever")["range"]
    assert lever["lower"] == CONFIG
    assert lever["upper"]["source"] == "limit_mate"


def test_a_computed_range_is_written_and_said_so(tmp_path):
    """A range the build worked out (the closed-loop analysis sets
    ``"computed"``) is a real range: the row keeps it."""
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.link_table import link_table
    from sw2robot.exporter.model import build_model

    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(_graph())
    arm = next(j for j in model.joints if j.child == "arm")
    arm.lower, arm.upper = -0.4, 0.9
    arm.range_origin = range_origin("computed")
    assert _by_child(link_table(model, None), "arm")["range"] == \
        range_origin("computed")
    path = tmp_path / "t.joints.yaml"
    with contextlib.redirect_stdout(io.StringIO()):
        jointcfg.write_template(model, str(path))
    row = _row(path.read_text("utf-8"), "arm")
    assert "lower: -0.4" in row and "upper: 0.9" in row, row
    assert "gives no range" not in row


def test_an_older_table_without_origins_is_rebuilt(pkg):
    from sw2robot.exporter.link_table import package_table, table_path

    _build(pkg)
    urdf = pkg / "urdf" / f"{ROBOT}.urdf"
    path = table_path(str(urdf))
    table = json.loads(open(path, encoding="utf-8").read())
    for j in table["joints"].values():
        del j["range"]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(table, f)
    again = package_table(str(pkg), str(urdf))
    assert _by_child(again, "arm")["range"] == range_origin("none")


def test_an_editor_edit_of_something_else_keeps_the_range_open(pkg):
    from test_config_invariants import _post
    from test_joint_edit_type_parity import _serving

    urdf, _table = _build(pkg)
    yml = pkg / f"{ROBOT}.joints.yaml"
    with _serving(pkg) as base:
        code, reply = _post(base, "/api/set_physics", {"physics": [
            {"child": "arm", "damping": 0.5, "effort": 3.0}]})
        assert code == 200, reply
    row = _row(yml.read_text("utf-8"), "arm")
    assert "effort: 3" in row, row
    assert not _states_range(row), row
    urdf2, table2 = _build(pkg, yml)
    assert _by_child(table2, "arm")["range"] == range_origin("none")
    assert _limit(urdf2, "arm") == _limit(urdf, "arm")


def _origins(model):
    from sw2robot.exporter.link_table import link_table

    return {j["child"]: j["range"]
            for j in link_table(model, None)["joints"].values()}


def _rebuilt(graph, model, tmp_path, edit=None, **config):
    """``graph`` built again from the joints.yaml written for ``model``,
    ``edit`` applied to its text first, ``config`` keys added."""
    import yaml

    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.model import build_model

    path = tmp_path / "rebuilt.joints.yaml"
    with contextlib.redirect_stdout(io.StringIO()):
        jointcfg.write_template(model, str(path))
    text = path.read_text("utf-8")
    cfg = yaml.safe_load(edit(text) if edit else text)
    cfg.update(config)
    with contextlib.redirect_stdout(io.StringIO()):
        return build_model(graph, config=cfg)


def test_a_carried_limit_mate_keeps_its_origin_on_a_rebuild(tmp_path):
    """A limit mate between parts on either side of a slide reaches it
    (``_carry_limits``); the row the build wrote leaves it to the CAD."""
    from test_carry_mate_limits import TRAVEL, _config
    from test_carry_mate_limits import _graph as _guided

    from sw2robot.exporter.model import build_model

    graph = _guided()
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(graph, config=_config())
    first = _origins(model)["slider"]
    assert {e["source"] for e in first.values()} == {"limit_mate"}
    again = _rebuilt(graph, model, tmp_path, exclude=["guide"])
    assert _origins(again)["slider"] == first
    # a value a person changed is theirs, on that end only
    changed = _rebuilt(graph, model, tmp_path, exclude=["guide"],
                       edit=lambda t: _state_end(t, "upper", 0.01))
    slider = next(j for j in changed.joints if j.child == "slider")
    assert slider.upper == 0.01 != TRAVEL
    assert _origins(changed)["slider"] == {"lower": first["lower"],
                                           "upper": CONFIG}


def test_a_computed_range_reads_back_as_computed(tmp_path):
    """A row restating the range the build computed over its master's
    recorded range is the build's, as a restated limit mate's is
    (link_table's docstring)."""
    from test_loop_mimic import _parallelogram

    from sw2robot.exporter.model import build_model

    graph = _parallelogram()
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(graph)
    first = _origins(model)
    computed = {c for c, r in first.items() if r == range_origin("computed")}
    assert computed
    again = _rebuilt(graph, model, tmp_path)
    for child in computed:
        assert _origins(again)[child] == range_origin("computed"), child
    ranges = {j.child: (j.lower, j.upper) for j in model.joints}
    assert {j.child: (j.lower, j.upper) for j in again.joints} == ranges


def test_an_addin_range_is_its_own_on_a_first_build_and_a_rebuild(tmp_path):
    """A range an SW2URDF add-in configuration saved in the CAD gives is
    ``"sw2urdf"``, not stated in the joint config, also when built again
    from the joints.yaml the build wrote."""
    from test_sw2urdf_inverted_limits import _build as _addin_build
    from test_sw2urdf_inverted_limits import _package

    pkg = _package(tmp_path / "arm", -0.5, 0.7)
    table = pkg / "urdf" / f"{pkg.name}.links.json"
    urdf = pkg / "urdf" / f"{pkg.name}.urdf"
    _addin_build(pkg, config=False)
    first, text = json.loads(table.read_text("utf-8")), urdf.read_bytes()
    ranges = {n: j["range"] for n, j in first["joints"].items()
              if j["range"]}
    assert ranges and all(r == range_origin("sw2urdf")
                          for r in ranges.values()), ranges
    _addin_build(pkg)
    again = json.loads(table.read_text("utf-8"))
    assert {n: again["joints"][n]["range"] for n in ranges} == ranges
    assert urdf.read_bytes() == text


def test_a_flipped_row_restating_the_limit_mate_keeps_its_origin(tmp_path):
    """``flip_axis`` turns the row's values with the axis (the editor
    converts them with the flag): the mate's range turned is still the
    mate's."""
    from sw2robot.exporter.model import build_model

    graph = _graph()
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(graph)
    mate = _origins(model)["lever"]

    def flip(text):
        row = _row(text, "lever")
        assert "lower: -0.5" in row and "upper: 0.7" in row, row
        turned = row.replace("lower: -0.5", "lower: -0.7").replace(
            "upper: 0.7", "upper: 0.5\n    flip_axis: true")
        return text.replace(row, turned, 1)

    again = _rebuilt(graph, model, tmp_path, edit=flip)
    lever = next(j for j in again.joints if j.child == "lever")
    assert (lever.lower, lever.upper) == (-0.7, 0.5)
    assert _origins(again)["lever"] == {"lower": mate["upper"],
                                        "upper": mate["lower"]}
