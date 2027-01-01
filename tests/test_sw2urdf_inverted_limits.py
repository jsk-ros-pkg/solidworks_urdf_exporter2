"""SW2URDF add-in limits written the wrong way round (lower above upper).

The add-in's data is read in one place; a pair given as lower 0, upper -2.35
is put in order there and told once.  The first build, a second build with
the joints.yaml the first one wrote, and an edit in the editor then all see
the ordered pair.  A joints.yaml a person wrote that way is still refused.
"""
import contextlib
import io
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from lf_files import write_lf
from test_config_invariants import _post, _serve

from sw2robot.exporter import report
from sw2robot.exporter.jointcfg import ConfigError

SOURCE = Path(__file__).resolve().parent / "fixtures" / "ros_examples" / (
    "3_DOF_ARM")
_DOUBLE = ('<Value i:type="a:double" '
           'xmlns:a="http://www.w3.org/2001/XMLSchema">{}</Value>')
_TYPE = re.compile(r"(<AttributeType>type</AttributeType><IsRequired>true"
                   r"</IsRequired><Value [^>]*>)continuous(</Value>)")


def _set_limit(xml, attr, value):
    """``xml`` with the first nil ``attr`` of a Limit set to ``value``."""
    pat = re.compile(rf"(<AttributeType>{attr}</AttributeType><IsRequired>"
                     rf"(?:true|false)</IsRequired>)<Value i:nil=\"true\"/>")
    return pat.sub(lambda m: m.group(1) + _DOUBLE.format(value), xml, 1)


def _package(dst, lower, upper):
    """The add-in example arm in ``dst``, its first moving joint made
    revolute with the add-in limits ``lower``/``upper``."""
    shutil.copytree(SOURCE, dst)
    graph = json.loads((dst / "graph.json").read_text(encoding="utf-8"))
    xml = graph["sw2urdf_config_xml"]
    xml = _TYPE.sub(r"\1revolute\2", xml, 1)
    start = xml.index(">revolute<")
    head, tail = xml[:start], xml[start:]
    for attr, value in (("lower", lower), ("upper", upper),
                        ("effort", 5), ("velocity", 2)):
        tail = _set_limit(tail, attr, value)
    graph["sw2urdf_config_xml"] = head + tail
    graph["robot_name"] = dst.name
    write_lf(dst / "graph.json", json.dumps(graph))
    return dst


def _build(pkg, config=True):
    from sw2robot.exporter.export import build

    out = io.StringIO()
    yml = pkg / f"{pkg.name}.joints.yaml"
    with contextlib.redirect_stdout(out):
        build(str(pkg), config_path=str(yml) if config and yml.exists()
              else None, check_geometry=False)
    return out.getvalue()


def _revolute(pkg):
    root = ET.parse(pkg / "urdf" / f"{pkg.name}.urdf").getroot()
    (joint,) = [j for j in root.iter("joint")
                if j.get("type") == "revolute"]
    lim = joint.find("limit")
    return joint, float(lim.get("lower")), float(lim.get("upper"))


def _notes(pkg):
    return [n for n in report.read_report(
        str(pkg), str(pkg / "urdf" / f"{pkg.name}.urdf"))
        if "wrong way round" in n["message"]]


def test_inverted_addin_limits_are_ordered_once(tmp_path):
    pkg = _package(tmp_path / "arm", 0, -2.35)
    out = _build(pkg, config=False)
    joint, lo, up = _revolute(pkg)
    # in order; the axis sign the build picks may mirror the pair
    assert lo < up and sorted(map(abs, (lo, up))) == [0.0, 2.35]
    assert out.count("wrong way round") == 1, out
    assert "lower 0, upper -2.35" in out
    (note,) = _notes(pkg)
    assert note["kind"] == "corrected"
    assert note["subject"] == joint.get("name")

    # the template leaves the range to the add-in's, in order
    text = (pkg / "arm.joints.yaml").read_text(encoding="utf-8")
    assert not [r for r in yaml.safe_load(text)["joints"] if "lower" in r]
    assert f"# lower: {lo:g}   # from the SW2URDF configuration" in text
    assert f"# upper: {up:g}   # from the SW2URDF configuration" in text

    # a second build with the joints.yaml the first one wrote
    _build(pkg)
    assert _revolute(pkg)[1:] == (lo, up)

    # one edit through the editor
    child = joint.find("child").get("link")
    with _serve(pkg) as url:
        code, reply = _post(url, "/api/set_limits", {"limits": [
            {"child": child, "lower": -1.0, "upper": 0.5}]})
    assert code == 200, reply
    assert _revolute(pkg)[1:] == (-1.0, 0.5)


def test_ordered_addin_limits_are_not_reported(tmp_path):
    pkg = _package(tmp_path / "arm", -2.35, 0)
    out = _build(pkg, config=False)
    lo, up = _revolute(pkg)[1:]
    assert lo < up and sorted(map(abs, (lo, up))) == [0.0, 2.35]
    assert "wrong way round" not in out
    assert not _notes(pkg)


def test_a_hand_written_inverted_row_is_still_refused(tmp_path):
    pkg = _package(tmp_path / "arm", -2.35, 0)
    _build(pkg, config=False)
    yml = pkg / "arm.joints.yaml"
    doc = yaml.safe_load(yml.read_text(encoding="utf-8"))
    (row,) = [r for r in doc["joints"] if r["type"] == "revolute"]
    row["lower"], row["upper"] = 1.0, -1.0
    write_lf(yml, yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(ConfigError, match="lower 1 is above upper -1"):
        _build(pkg)
