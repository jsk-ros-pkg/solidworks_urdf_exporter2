"""The build report: what a build inferred or corrected on its own is written
beside the URDF (``<urdf stem>.build_report.json``), not only printed."""
import json
import os
import shutil

import pytest

from sw2robot.exporter import report

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "examples")


def _copy_example(name, tmp_path):
    src = os.path.join(EXAMPLES, name)
    if not os.path.isfile(os.path.join(src, "graph.json")):
        pytest.skip(f"missing {name} example")
    dst = tmp_path / name
    shutil.copytree(src, dst)
    return str(dst)


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="unknown build note kind"):
        report.note("oops", "message")


def test_notes_outside_a_build_are_only_printed(capsys):
    report.note("inferred", "a guess")
    assert "WARN: a guess" in capsys.readouterr().out


def test_ignored_notes_are_not_recorded():
    with report.collecting() as notes:
        report.note("inferred", "kept")
        with report.ignoring():
            report.note("inferred", "dropped")
    assert [n.message for n in notes] == ["kept"]


def test_a_repeated_note_is_written_once(tmp_path):
    notes = [report.Note("inferred", "same", "a")] * 2
    (tmp_path / "urdf").mkdir()
    path = report.write_report(str(tmp_path), str(tmp_path / "urdf" / "r.urdf"),
                               notes)
    assert path == str(tmp_path / "urdf" / "r.build_report.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    assert data == {"urdf": "urdf/r.urdf",
                    "notes": [{"kind": "inferred", "message": "same",
                               "subject": "a"}]}


def test_an_approximated_inertia_is_reported(tmp_path):
    """The fingertip's base mesh is not watertight: its inertia comes from the
    convex hull, which the build used to say only in a log line (and, from
    the second build of the same file on, not at all)."""
    from sw2robot.exporter.export import build

    pkg = _copy_example("fingertip", tmp_path)
    urdf = build(pkg, check_geometry=False)
    for _ in range(2):          # the second build reports it as well
        notes = report.read_report(pkg, urdf)
        assert [n for n in notes if n["kind"] == "inferred"
                and n["message"].endswith(": inertia approximated (hull)")
                ], notes
        urdf = build(pkg, check_geometry=False)


def test_a_clean_build_writes_an_empty_report(tmp_path):
    from sw2robot.exporter.export import build

    pkg = _copy_example("hook_robot", tmp_path)
    urdf = build(pkg, config_path=os.path.join(pkg, "hook_robot.joints.yaml"),
                 check_geometry=False)
    assert os.path.isfile(report.report_path(pkg, urdf))
    assert report.read_report(pkg, urdf) == []


def test_a_package_given_by_a_relative_path_gets_its_report(tmp_path,
                                                            monkeypatch):
    """``build("pkg")`` returns ``pkg/urdf/<robot>.urdf``, relative to the
    working directory; the report went to ``pkg/pkg/urdf/...`` and the build
    failed after writing the URDF."""
    from sw2robot.exporter.export import build

    _copy_example("hook_robot", tmp_path)
    monkeypatch.chdir(tmp_path)
    urdf = build("hook_robot",
                 config_path=os.path.join("hook_robot",
                                          "hook_robot.joints.yaml"),
                 check_geometry=False)
    assert os.path.isfile(os.path.join("hook_robot", "urdf",
                                       "hook_robot.build_report.json"))
    assert report.read_report("hook_robot", os.path.abspath(urdf)) == []
