"""Failed reads from a live SolidWorks reach the user, once per run.

There is no SolidWorks here: components are small fakes with the members
the readers ask for, and :class:`FakeComError` has the shape of
``pywintypes.com_error``.
"""
import contextlib
import logging
import os
import sys

import pytest
import trimesh

from sw2robot.exporter import export, read_failures, report
from sw2robot.exporter.graph_builder import GraphBuilder
from sw2robot.exporter.modelparts.com_document import capture_deep_worlds
from sw2robot.exporter.state import GraphState, ReadFailure
from sw2robot.exporter.swcom import SolidWorksUnavailable

RPC_S_SERVER_UNAVAILABLE = -2147023174
E_FAIL = -2147467259
IDENTITY = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0, 0.1, 0.2, 0.3]


@pytest.fixture(autouse=True)
def _no_typelibs(monkeypatch):
    """No SolidWorks type library here: ``as_iface`` hands objects back."""
    monkeypatch.setattr("sw2robot.exporter.swcom.ensure_typelibs",
                        lambda: None)


class FakeComError(Exception):
    def __init__(self, hresult, text="COM error"):
        super().__init__(hresult, text, None, None)
        self.hresult = hresult


class _Transform:
    ArrayData = IDENTITY


TRANSFORM = _Transform()


class _Comp:
    """An ``IComponent2``: suppressed, hidden, or with no transform."""

    def __init__(self, name, suppression=2, visible=True,
                 transform=TRANSFORM, raises=None):
        self.Name2 = name
        self._suppression = suppression
        self.Visible = visible
        self._transform = transform
        self._raises = raises

    def GetSuppression(self):
        return self._suppression

    def GetPathName(self):
        return f"/cad/{self.Name2}.SLDPRT"

    @property
    def Transform2(self):
        if self._raises is not None:
            raise self._raises
        return self._transform


class _Doc:
    def __init__(self, comps):
        self._comps = comps

    def GetComponents(self, _top_level_only):
        return self._comps


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records
            if r.name == read_failures.__name__
            and r.levelno >= logging.WARNING]


def test_components_not_in_the_robot_give_no_warning(caplog):
    doc = _Doc([_Comp("base-1"),
                _Comp("plate-1", suppression=0, transform=None),
                _Comp("arm-1", visible=False, transform=None)])
    with caplog.at_level(logging.WARNING), read_failures.collecting() as seen:
        worlds, hidden = capture_deep_worlds(doc)
    assert list(worlds) == ["base-1"]
    assert hidden == ["arm-1"]
    assert dict(seen) == {}
    assert _warnings(caplog) == []


def test_a_component_with_no_transform_is_told_once_by_name(caplog):
    doc = _Doc([_Comp("base-1"), _Comp("arm-1", transform=None),
                _Comp("plate-1", raises=FakeComError(E_FAIL))])
    with caplog.at_level(logging.WARNING), read_failures.collecting():
        worlds, _hidden = capture_deep_worlds(doc)
        # nothing is told while the run goes on
        assert _warnings(caplog) == []
    assert list(worlds) == ["base-1"]
    told = "\n".join(_warnings(caplog))
    assert "2 read(s) from SolidWorks failed" in told
    assert "reading the placement failed 2 time(s), on arm-1, plate-1" in told
    assert "SolidWorks gave no transform" in told
    assert "NoneType" not in told


def test_a_dead_solidworks_reading_a_transform_stops_the_run():
    doc = _Doc([_Comp("arm-1", raises=FakeComError(
        RPC_S_SERVER_UNAVAILABLE, "The RPC server is unavailable."))])
    with pytest.raises(SolidWorksUnavailable) as info, \
            read_failures.collecting():
        capture_deep_worlds(doc)
    assert "arm-1" in str(info.value)


def test_a_run_that_stops_early_still_tells_what_it_collected(caplog):
    with caplog.at_level(logging.WARNING), \
            pytest.raises(RuntimeError, match="stopped"), \
            read_failures.collecting():
        read_failures.record(read_failures.MASS, "/cad/arm.SLDPRT",
                             FakeComError(E_FAIL))
        raise RuntimeError("stopped")
    told = "\n".join(_warnings(caplog))
    assert "reading mass properties failed 1 time(s), on arm.SLDPRT" in told


def test_many_parts_are_counted_not_listed_one_line_each(caplog):
    with caplog.at_level(logging.WARNING), read_failures.collecting():
        for i in range(8):
            read_failures.record(read_failures.MATERIAL, f"/cad/plate{i}.SLDPRT",
                                 FakeComError(E_FAIL))
    told = _warnings(caplog)
    assert len(told) == 2                   # the header and one kind
    assert "failed 8 time(s)" in told[1]
    assert "and 3 more" in told[1]


def test_a_nested_run_adds_to_the_outer_one(caplog):
    with caplog.at_level(logging.WARNING), read_failures.collecting() as outer:
        with read_failures.collecting():
            read_failures.record(read_failures.FRAMES, "base", detail="none")
        assert _warnings(caplog) == []
        assert list(outer) == [read_failures.FRAMES]
    assert len(_warnings(caplog)) == 2


class _Session:
    """The SolidWorks session ``extract()`` is handed (the editor's own)."""

    def api_batch(self):
        return contextlib.nullcontext()


def _extract(monkeypatch, tmp_path, comps, fail_with=None):
    """Run the body of the editor's extraction job with a fake reading of
    ``comps``: ``(state or None, what progress() was given)``."""
    def fake_extract_into(_sw, _assembly, pkg_dir, _meshes, robot_name, _say,
                          _part=None, **_kw):
        capture_deep_worlds(_Doc(comps))
        if fail_with is not None:
            raise fail_with
        g = GraphBuilder(robot_name)
        g.add_part("base", trimesh.creation.box((0.1, 0.1, 0.02)), fixed=True)
        g.add_part("arm", trimesh.creation.box((0.02, 0.02, 0.1)))
        g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1],
                    lower=-1.0, upper=1.0)
        g.write(os.path.dirname(pkg_dir))
        path = os.path.join(pkg_dir, "graph.json")
        graph = GraphState.load(path)
        graph.read_failures = read_failures.collected()
        graph.save(path)

    monkeypatch.setattr(export, "_extract_into", fake_extract_into)
    said = []
    from sw2robot.editor import core
    try:
        state = core.extract_and_import(
            str(tmp_path / "robot.SLDASM"), out_dir=str(tmp_path / "out"),
            progress=said.append, sw=_Session())
    except ValueError:
        return None, said
    return state, said


def _cad_notes(state):
    urdf = os.path.relpath(state.urdf_path, state.package_dir)
    return [n["message"] for n in report.read_report(state.package_dir, urdf)
            if n["kind"] == "cad" and "placement" in n["message"]]


@pytest.mark.parametrize("bad", [
    {"raises": FakeComError(E_FAIL)},      # SolidWorks refuses the question
    {"transform": None}])                  # or gives no answer
def test_a_failed_read_reaches_the_editor_the_graph_and_every_build(
        monkeypatch, tmp_path, bad):
    state, said = _extract(monkeypatch, tmp_path,
                           [_Comp("base-1"), _Comp("arm-1", **bad)])
    # the editor's job log is what progress() was given
    assert len([m for m in said if "WARN" in m]) == 1
    assert len([m for m in said if "placement" in m and "arm-1" in m]) == 1
    graph = GraphState.load(os.path.join(state.package_dir, "graph.json"))
    assert [(f.kind, f.part) for f in graph.read_failures] \
        == [("placement", "arm-1")]
    assert len(_cad_notes(state)) == 1 and "arm-1" in _cad_notes(state)[0]
    # a package opened and built later still says it
    export.build(state.package_dir)
    assert len(_cad_notes(state)) == 1

    # a new extraction replaces them
    state, said = _extract(monkeypatch, tmp_path, [_Comp("base-1")])
    assert not [m for m in said if "WARN" in m]
    with open(os.path.join(state.package_dir, "graph.json"),
              encoding="utf-8") as f:
        assert "read_failures" not in f.read()
    assert _cad_notes(state) == []


def test_an_extraction_that_stops_tells_the_editor_what_it_collected(
        monkeypatch, tmp_path):
    state, said = _extract(monkeypatch, tmp_path,
                           [_Comp("arm-1", transform=None)],
                           fail_with=ValueError("no usable components"))
    assert state is None
    assert [m for m in said if "placement" in m and "arm-1" in m]


def test_reading_the_frames_again_keeps_the_other_failures(
        monkeypatch, tmp_path):
    state, _said = _extract(monkeypatch, tmp_path, [_Comp("base-1")])
    path = os.path.join(state.package_dir, "graph.json")
    graph = GraphState.load(path)
    mass = ReadFailure(kind="mass", part="arm.SLDPRT", error="E()")
    graph.read_failures = [
        mass, ReadFailure(kind="frame", part="arm.SLDPRT", error="old")]
    graph.source_assembly = str(tmp_path / "robot.SLDASM")
    graph.save(path)
    (tmp_path / "robot.SLDASM").write_bytes(b"")

    class _Frames(_Session):
        def open_copy(self, *_a, **_k):
            read_failures.record(read_failures.FRAMES, "base", detail="none")
            return object()

        def close_doc(self, _doc):
            pass

    monkeypatch.setattr(export, "solidworks_job_lock",
                        lambda **_k: contextlib.nullcontext())
    for name in ("extract_coordinate_systems", "extract_reference_axes"):
        monkeypatch.setattr(export, name, lambda *_a, **_k: [])
    monkeypatch.setattr(export, "_live_subassembly_docs", lambda *_a, **_k: {})
    export.refresh_frames(state.package_dir, sw=_Frames())
    assert [(f.kind, f.part) for f in GraphState.load(path).read_failures] \
        == [("mass", "arm.SLDPRT"), ("frame", "base")]


def test_a_kind_of_a_newer_version_is_still_told():
    graph = GraphState(robot_name="arm", source_assembly="arm.SLDASM",
                       read_failures=[ReadFailure(kind="belt", error="E()")])
    with report.collecting() as notes:
        read_failures.report_in_build(graph)
    assert "reading belt failed 1 time(s)" in notes[0].message


def test_a_failed_mass_read_of_a_part_is_recorded():
    from sw2robot.exporter.modelparts import mass

    class _Part:
        def GetPathName(self):
            return "/cad/arm.SLDPRT"

        @property
        def Extension(self):
            raise FakeComError(E_FAIL)

    with read_failures.collecting() as seen:
        assert mass._sw_props_of(_Part()) is None
    assert [n for n, _ in seen[read_failures.MASS]] == ["arm.SLDPRT"]


def test_extract_cli_configures_logging(monkeypatch):
    from sw2robot import _log
    from sw2robot.exporter import extract as extract_cli

    called = []
    monkeypatch.setattr(_log, "configure_cli_logging",
                        lambda: called.append(True))
    monkeypatch.setattr(extract_cli, "extract", lambda *a, **k: "/out/robot")
    monkeypatch.setattr(sys, "argv", ["sw2urdf-extract", "/cad/robot.SLDASM"])
    assert extract_cli.main() == 0
    assert called == [True]
