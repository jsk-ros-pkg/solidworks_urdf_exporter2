"""One CAD run must leave every assembly configuration usable offline."""
import contextlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from sw2robot.exporter import export, snapshots

FIXTURE = Path(__file__).parent / "fixtures/ros_examples/4_WHEELER"


def _session(names):
    return SimpleNamespace(api_batch=contextlib.nullcontext,
                           app=SimpleNamespace(GetConfigurationNames=lambda path: names))


@pytest.mark.parametrize("names", [["Default", "三輪"], ["三輪", "Default"]])
def test_positive_extract_indexes_each_configuration(tmp_path, monkeypatch, names):
    monkeypatch.setattr(export, "solidworks_job_lock",
                        lambda **kw: contextlib.nullcontext())
    calls = []

    def capture(sw, source, pkg, meshes, robot, *args, configuration=None, **kw):
        active = configuration or "Default"
        calls.append(active)
        Path(pkg, "graph.json").write_text(json.dumps({
            "configuration": active, "configurations": names, "robot_name": robot,
        }), encoding="utf-8")
        Path(meshes, "wheel").write_bytes(active.encode())

    monkeypatch.setattr(export, "_extract_into", capture)
    out = tmp_path / "demo"
    out.mkdir()
    settings = out / "demo.joints.yaml"
    original = b"joint_names: {a: b}  # keep\r\n"
    settings.write_bytes(original)
    export.extract("demo.SLDASM", tmp_path, sw=_session(names), all_configurations=True)
    assert sorted(calls) == sorted(names)
    index = yaml.safe_load((out / "configurations.yaml").read_bytes())
    assert index["active"] == "Default"
    assert list(index["snapshots"]) == names
    for name, rel in index["snapshots"].items():
        assert (out / rel / "meshes/wheel").read_bytes() == name.encode()
    assert settings.read_bytes() == original

    before = (out / "configurations.yaml").read_bytes()
    (out / "meshes/wheel").write_bytes(b"existing")
    monkeypatch.setattr(snapshots, "write", lambda *_: pytest.fail("index write"))
    with pytest.raises(pytest.fail.Exception, match="index write"):
        export.extract("demo.SLDASM", tmp_path, sw=_session(names), configuration="三輪",
                       all_configurations=True)
    assert (out / "configurations.yaml").read_bytes() == before
    assert (out / "meshes/wheel").read_bytes() == b"existing"
    assert (out / index["snapshots"]["Default"] / "meshes/wheel").read_bytes() == b"Default"


@pytest.mark.parametrize("names", [["A", "a"], ["動", "動"], ["", "A"], ["A", "  "], [None]])
def test_negative_bad_names_never_capture(tmp_path, names):
    with pytest.raises(ValueError, match="empty or duplicate"):
        snapshots.capture(tmp_path, names, None, pytest.fail, print)
    assert not list(tmp_path.iterdir())


def test_unknown_selection_never_captures(tmp_path):
    with pytest.raises(ValueError, match="unknown SolidWorks configuration"):
        snapshots.capture(tmp_path, ["Default", "三輪"], "default", pytest.fail, print)
    assert not list(tmp_path.iterdir())


def test_failed_rebuild_closes_copy_without_publishing(tmp_path, monkeypatch):
    active = SimpleNamespace(Name="Default")

    def switch(name):
        active.Name = name
        return True

    doc = SimpleNamespace(GetConfigurationNames=lambda: ["Default", "三輪"],
                          ConfigurationManager=SimpleNamespace(ActiveConfiguration=active),
                          ShowConfiguration2=switch, EditRebuild3=lambda: False,
                          GetTitle="demo")
    closed = []
    sw = SimpleNamespace(open_copy=lambda _: doc, close_doc=closed.append)
    monkeypatch.setattr(export, "as_iface", lambda d, _: d)
    with pytest.raises(ValueError, match=r"rebuild.*三輪"):
        export._extract_into(sw, "demo.SLDASM", tmp_path, tmp_path / "meshes",
                             "demo", print, configuration="三輪", snapshot=True)
    assert closed == [doc]
    assert not list(tmp_path.iterdir())


def test_snapshot_refuses_a_borrowed_document(tmp_path, monkeypatch):
    active = SimpleNamespace(Name="Default")
    doc = SimpleNamespace(GetConfigurationNames=lambda: ["Default", "三輪"],
                          ConfigurationManager=SimpleNamespace(ActiveConfiguration=active),
                          ShowConfiguration2=pytest.fail, EditRebuild3=pytest.fail,
                          GetTitle="demo")
    sw = SimpleNamespace(open_copy=lambda _: doc, close_doc=lambda d: None,
                         _reused_titles={"demo"})
    monkeypatch.setattr(export, "as_iface", lambda d, _: d)
    with pytest.raises(ValueError, match="Close the open assembly"):
        export._extract_into(sw, "demo.SLDASM", tmp_path, tmp_path / "meshes",
                             "demo", print, configuration="三輪", snapshot=True)


def test_single_configuration_keeps_original_layout(monkeypatch, tmp_path):
    monkeypatch.setattr(export, "solidworks_job_lock", lambda **kw: contextlib.nullcontext())
    calls = []
    monkeypatch.setattr(export, "_extract_into",
                        lambda *args, **kw: calls.append((args[2:4], kw.get("snapshot"))))
    pkg = Path(export.extract("demo.SLDASM", tmp_path, sw=_session(["Default"])))
    assert calls == [((str(pkg), str(pkg / "meshes")), None)]
    assert list(pkg.iterdir()) == [pkg / "meshes"]


def _capture_fixture(dest, name, names):
    graph = json.loads((FIXTURE / "graph.json").read_bytes())
    shutil.copytree(FIXTURE / "meshes", dest / "meshes", dirs_exist_ok=True)
    state = dict(graph, configuration=name or names[0], configurations=names)
    if name == "三輪":
        state["components"] = graph["components"][:-1]
        state["edges"] = []
        state["sw2urdf_config_xml"] = None
    (dest / "graph.json").write_text(json.dumps(state), encoding="utf-8")


def test_offline_selection_rebuilds_geometry(tmp_path):
    names = ["Default", "三輪"]
    snapshots.capture(tmp_path, names, None,
                      lambda dest, name: _capture_fixture(dest, name, names), print)
    robot = json.loads((FIXTURE / "graph.json").read_bytes())["robot_name"]
    for name, count in (("Default", 5), ("三輪", 4), ("Default", 5)):
        caches = [Path(str(mesh) + ".glb") for mesh in (tmp_path / "meshes").glob("*.3dxml")]
        if name == "三輪":
            assert caches
            for cache in caches:
                cache.write_bytes(b"stale")
        snapshots.write(tmp_path, {**snapshots.read(tmp_path), "active": name})
        # each configuration from the CAD defaults: the template the first
        # build wrote names parts another configuration suppresses
        export.build(str(tmp_path), check_geometry=False, fresh_config=True)
        tree = ET.parse(tmp_path / "urdf" / (robot + ".urdf"))
        assert len(tree.findall("link/visual")) == count
        assert json.loads((tmp_path / "graph.json").read_bytes())["configuration"] == name
        assert not any(cache.exists() for cache in caches)


@pytest.mark.parametrize("names", [["Default"], ["Default", "三輪"]])
def test_default_extraction_reads_one_document_and_lists_nothing(monkeypatch, tmp_path, names):
    """Without the opt-in an extraction is what it always was: the closed
    file's configuration list is never asked for, one document is opened, and
    no index or snapshot folder is written."""
    active = SimpleNamespace(Name=names[-1])
    doc = SimpleNamespace(GetTitle="demo", GetConfigurationNames=lambda: names,
                          ShowConfiguration2=pytest.fail,
                          ConfigurationManager=SimpleNamespace(ActiveConfiguration=active))
    opened, captured = [], []
    sw = SimpleNamespace(api_batch=contextlib.nullcontext,
                         app=SimpleNamespace(GetConfigurationNames=pytest.fail),
                         open_copy=lambda path: opened.append(path) or doc,
                         close_doc=lambda doc: None)
    monkeypatch.setattr(export, "solidworks_job_lock", lambda **kw: contextlib.nullcontext())
    monkeypatch.setattr(export, "as_iface", lambda d, _: d)
    monkeypatch.setattr(export, "_capture_assembly", lambda *args: captured.append(args[-1]))
    pkg = Path(export.extract("demo.SLDASM", tmp_path, sw=sw))
    assert len(opened) == 1 and captured == [names[-1]]
    assert sorted(p.name for p in pkg.iterdir()) == ["meshes"]


def test_default_extraction_drops_a_stale_index(monkeypatch, tmp_path):
    """A plain re-extraction replaces the package root, so an index left by an
    earlier capture no longer describes it."""
    monkeypatch.setattr(export, "solidworks_job_lock", lambda **kw: contextlib.nullcontext())
    monkeypatch.setattr(export, "_extract_into", lambda *args, **kw: None)
    pkg = tmp_path / "demo"
    pkg.mkdir()
    (pkg / "configurations.yaml").write_text("active: A\n", encoding="utf-8")
    export.extract("demo.SLDASM", tmp_path, sw=_session(["A", "B"]))
    assert not (pkg / "configurations.yaml").exists()


def test_all_configurations_refuses_attach(tmp_path):
    with pytest.raises(ValueError, match="cannot attach"):
        export.extract("demo.SLDASM", tmp_path, attach=True, all_configurations=True)


def test_one_configuration_needs_no_snapshot(monkeypatch, tmp_path):
    monkeypatch.setattr(export, "solidworks_job_lock", lambda **kw: contextlib.nullcontext())
    calls = []
    monkeypatch.setattr(export, "_extract_into",
                        lambda *args, **kw: calls.append(kw.get("snapshot")))
    pkg = Path(export.extract("demo.SLDASM", tmp_path, sw=_session(["Default"]),
                              all_configurations=True))
    assert calls == [None]
    assert not (pkg / "configurations.yaml").exists()


@pytest.mark.parametrize("module", ["extract", "export"])
@pytest.mark.parametrize("flag", [[], ["--all-configurations"]])
def test_all_configurations_cli(monkeypatch, module, flag):
    import importlib

    cli = importlib.import_module("sw2robot.exporter." + module)
    seen = {}
    monkeypatch.setattr(cli, module, lambda *args, **kw: seen.update(kw))
    monkeypatch.setattr("sys.argv", [module, "demo.SLDASM", *flag,
                                     "--configuration", "三輪"])
    cli.main()
    assert seen["configuration"] == "三輪"
    assert seen["all_configurations"] is bool(flag)
