"""Unlinking a mimic the source states, and emptying a declared value.

A GraphBuilder joint declared with ``mimic=`` (as an SW2URDF add-in joint)
states its mimic, effort and velocity; a joints.yaml row that leaves one out
takes the source's (``jointcfg.over_source``).  So the editor's unlink writes
``mimic: false`` for such a joint, and only removes the key for one whose
source states none; emptying a declared effort is refused with the reason,
not answered "applied" while the URDF keeps the value.
"""
import xml.etree.ElementTree as ET
from unittest import mock

import numpy as np
import pytest
import trimesh
from test_config_invariants import _post, _serve

from sw2robot.exporter.export import build
from sw2robot.exporter.graph_builder import GraphBuilder
from sw2robot.exporter.jointcfg import over_source, write_template


def _pose(xyz):
    T = np.eye(4)
    T[:3, 3] = xyz
    return T


def _package(tmp_path):
    """base; arm on a declared hinge with effort/velocity; plate on a hinge
    that follows it; tip on a hinge with no mimic."""
    g = GraphBuilder("rig", unit="m", cad="trimesh")
    box = trimesh.creation.box(extents=[0.04, 0.02, 0.02])
    g.add_part("base", box, fixed=True, density=1000)
    g.add_part("arm", box, pose=_pose([0, 0.05, 0]), density=1000)
    g.add_part("plate", box, pose=_pose([0, -0.05, 0]), density=1000)
    g.add_part("tip", box, pose=_pose([0.05, 0, 0]), density=1000)
    g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1],
                lower=-1.0, upper=1.0, name="shoulder",
                effort=2.5, velocity=4.0)
    g.add_joint("base", "plate", "revolute", axis_dir=[0, 0, 1],
                lower=-1.0, upper=1.0, name="elbow",
                mimic={"joint": "shoulder", "multiplier": -1.0,
                       "offset": 0.0})
    g.add_joint("base", "tip", "revolute", axis_dir=[0, 0, 1],
                lower=-1.0, upper=1.0, name="wrist")
    pkg = g.write(str(tmp_path))
    build(pkg, check_geometry=False)
    from pathlib import Path
    return Path(pkg)


def _urdf(pkg):
    (urdf,) = (pkg / "urdf").glob("*.urdf")
    return {j.get("name"): j for j in ET.parse(urdf).getroot().iter("joint")}


def _yaml(pkg):
    (yml,) = pkg.glob("*.joints.yaml")
    return yml


def test_over_source_decides_row_over_source():
    src = {"effort": 2.0, "mimic": {"joint": "a"}}
    values, stated = over_source({}, src)
    assert values == {"effort": 2.0, "velocity": None,
                      "mimic": {"joint": "a"}}
    assert stated == ("effort", "mimic")
    for none in (False, {}):
        values, stated = over_source({"mimic": none}, src)
        assert values["mimic"] is None and "mimic" in stated
    assert over_source({"effort": 5.0}, src)[0]["effort"] == 5.0
    assert over_source({}, {"mimic": False})[1] == ()


def _built_model(pkg, config):
    """Build ``pkg`` with ``config``; -> the model the build made."""
    from sw2robot.exporter import pipeline

    made = []
    real = pipeline.normal_output

    def keep(*a, **k):
        out = real(*a, **k)
        made.append(out.model)
        return out
    with mock.patch.object(pipeline, "normal_output", keep):
        build(str(pkg), config_path=str(config), check_geometry=False)
    return made[-1]


def test_row_mimic_false_drops_declared_mimic_and_is_written(tmp_path):
    pkg = _package(tmp_path)
    text = _yaml(pkg).read_text(encoding="utf-8")
    declared = ("    mimic:\n      joint: shoulder\n      multiplier: -1\n"
                "      offset: 0\n")
    assert text.count(declared) == 1
    cfg = tmp_path / "edited.joints.yaml"
    cfg.write_text(text.replace(declared, "    mimic: false\n"),
                   encoding="utf-8", newline="\n")
    model = _built_model(pkg, cfg)
    assert _urdf(pkg)["elbow"].find("mimic") is None
    # the row the build writes for the joint says it too, so a build from
    # the written file makes the same robot
    again = tmp_path / "again.joints.yaml"
    write_template(model, str(again))
    written = again.read_text(encoding="utf-8")
    assert written.count("\n    mimic: false") == 1
    elbow = written.split("name:   elbow", 1)[1].split("- parent:", 1)[0]
    assert "mimic: false" in elbow
    _built_model(pkg, again)
    assert _urdf(pkg)["elbow"].find("mimic") is None
    # a joint whose source states no mimic gets no such line
    assert "mimic" not in written.split("name:   wrist", 1)[1].split(
        "\n\n", 1)[0]


@pytest.fixture
def served(tmp_path):
    pkg = _package(tmp_path)
    with _serve(pkg) as base:
        yield pkg, base


def test_unlink_declared_mimic_writes_false(served):
    pkg, base = served
    joints = _urdf(pkg)
    assert joints["elbow"].find("mimic") is not None
    child = joints["elbow"].find("child").get("link")
    before = _yaml(pkg).read_bytes()
    code, reply = _post(base, "/api/set_mimic",
                        {"changes": [{"child": child, "clear": True}]})
    assert code == 200, reply
    assert reply["applied"] == [child], reply
    assert _urdf(pkg)["elbow"].find("mimic") is None
    assert "\n    mimic: false" in _yaml(pkg).read_text(encoding="utf-8")
    # undo brings back the same bytes
    code, reply = _post(base, "/api/undo", {})
    assert code == 200, reply
    assert _yaml(pkg).read_bytes() == before
    # linking again replaces the false
    _post(base, "/api/set_mimic",
          {"changes": [{"child": child, "clear": True}]})
    code, reply = _post(base, "/api/set_mimic", {"changes": [{
        "child": child, "master": "shoulder", "multiplier": 2.0,
        "offset": 0.0}]})
    assert code == 200 and reply["applied"] == [child], reply
    text = _yaml(pkg).read_text(encoding="utf-8")
    assert "\n    mimic: false" not in text
    m = _urdf(pkg)["elbow"].find("mimic")
    assert m is not None and float(m.get("multiplier")) == 2.0


def test_unlink_row_mimic_removes_key(served):
    pkg, base = served
    joints = _urdf(pkg)
    child = joints["wrist"].find("child").get("link")
    code, reply = _post(base, "/api/set_mimic", {"changes": [{
        "child": child, "master": "shoulder", "multiplier": 1.0,
        "offset": 0.0}]})
    assert code == 200 and reply["applied"] == [child], reply
    code, reply = _post(base, "/api/set_mimic",
                        {"changes": [{"child": child, "clear": True}]})
    assert code == 200 and reply["applied"] == [child], reply
    assert _urdf(pkg)["wrist"].find("mimic") is None
    assert "\n    mimic: false" not in _yaml(pkg).read_text(encoding="utf-8")


def test_emptying_declared_effort_says_it_stays(served):
    pkg, base = served
    child = _urdf(pkg)["shoulder"].find("child").get("link")
    before = _yaml(pkg).read_bytes()
    code, reply = _post(base, "/api/set_physics",
                        {"physics": [{"child": child, "effort": None}]})
    assert code == 409, reply
    assert "source" in str(reply) and "effort" in str(reply)
    assert _yaml(pkg).read_bytes() == before
    lim = _urdf(pkg)["shoulder"].find("limit")
    assert float(lim.get("effort")) == 2.5


def test_unlink_in_a_package_an_older_version_built(tmp_path):
    """An older build's link table has no ``"source"``: it is made again, so
    the unlink still writes ``mimic: false``."""
    import json

    pkg = _package(tmp_path)
    build(str(pkg), config_path=str(_yaml(pkg)), check_geometry=False)
    (path,) = (p for p in pkg.rglob("*.links.json"))
    table = json.loads(path.read_text(encoding="utf-8"))
    for joint in table["joints"].values():
        del joint["source"]
    path.write_text(json.dumps(table), encoding="utf-8")
    child = _urdf(pkg)["elbow"].find("child").get("link")
    with _serve(pkg) as base:
        code, reply = _post(base, "/api/set_mimic",
                            {"changes": [{"child": child, "clear": True}]})
    assert code == 200 and reply["applied"] == [child], reply
    assert _urdf(pkg)["elbow"].find("mimic") is None
