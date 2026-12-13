"""A joint keeps its row's id whether its sub-assembly is kept whole or
expanded (issue #541).

The fixture is the issue's cart: two wheel sub-assemblies (hub + tire) on a
chassis, a ``graph.json`` written with ``GraphState`` (no SolidWorks
extract), and the joint config of a first build that kept each wheel whole,
then the editor's rename of ``chassis_1__wheel_1`` to ``left_wheel`` and a
mimic of it on ``wheel_2``.  An unnamed row into a wheel keeps the id
``chassis_1__wheel_1`` when a build variant or ``expand:`` binds it to the
hub, so the rename and the mimic stay with it.
"""
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

CART = Path(__file__).resolve().parent / "fixtures" / "issue541_cart"


def _joints(urdf):
    """``{joint name: (type, child, mimic master or None)}`` of a URDF."""
    out = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        mimic = j.find("mimic")
        out[j.get("name")] = (j.get("type"), j.find("child").get("link"),
                              None if mimic is None else mimic.get("joint"))
    return out


def _build(tmp_path, extra=None, variant=None):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    pkg = tmp_path / "cart"
    shutil.copytree(CART, pkg)
    path = pkg / "cart.joints.yaml"
    if extra:
        cfg = yaml.safe_load(path.read_text())
        path.write_text(yaml.safe_dump({**cfg, **extra}, sort_keys=False))
    build(str(pkg), config_path=str(path), check_geometry=False,
          variant=variant)
    name = "cart" if variant is None else f"cart_{variant}"
    return _joints(pkg / "urdf" / f"{name}.urdf")


def test_kept_whole_build_renames_and_mimics(tmp_path, capsys):
    joints = _build(tmp_path)
    assert joints["left_wheel"][:2] == ("revolute", "wheel_1")
    assert joints["chassis_1__wheel_2"] == ("revolute", "wheel_2",
                                            "left_wheel")
    assert "names no joint" not in capsys.readouterr().out


def test_variant_keeps_the_row_id(tmp_path, capsys):
    joints = _build(tmp_path, variant="modules")
    out = capsys.readouterr().out
    assert "names no joint" not in out
    assert joints["left_wheel"][:2] == ("revolute", "wheel_1")
    assert joints["chassis_1__wheel_2"] == ("revolute", "wheel_2",
                                            "left_wheel")


def test_expand_keeps_the_row_id(tmp_path, capsys):
    joints = _build(tmp_path, extra={"expand": ["wheel"]})
    out = capsys.readouterr().out
    assert "names no joint" not in out
    assert joints["left_wheel"][:2] == ("revolute", "wheel_1__hub_1")
    assert joints["chassis_1__wheel_2"] == ("revolute", "wheel_2__hub_1",
                                            "left_wheel")


def test_old_expanded_id_still_names_the_joint(tmp_path, capsys):
    """A rename written for the id an expanded build used to give (the bound
    pair) still reaches the joint, as a reference to its pair."""
    joints = _build(tmp_path, extra={
        "expand": ["wheel"],
        "joint_names": {"chassis_1__wheel_1__hub_1": "left_wheel"}})
    assert joints["left_wheel"][:2] == ("revolute", "wheel_1__hub_1")
    assert "use 'chassis_1__wheel_1'" in capsys.readouterr().out
