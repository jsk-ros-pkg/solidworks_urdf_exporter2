"""How long an output folder may be is decided once, before anything is
written (sw2robot.exporter.output_room), for every file the run writes.

The limit is a fake file system's (``path_limit``): paths over N characters
cannot be opened or made, on every system, so the folders stay short.  The
extraction is the real writers fed by a fake SolidWorks.
"""
import contextlib
import json
import os
import shutil
import sys
import tempfile

import path_limit
import pytest

from sw2robot import _cached_file
from sw2robot.exporter import build as build_cli
from sw2robot.exporter import export, mesh, output_room, write_failure
from sw2robot.exporter.write_failure import OutputFolderTooLong, write_room

EXAMPLE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "examples", "hook_robot")
MESHES = ("arm_1", "body_1", "hook_1")


def _example_graph(name):
    with open(os.path.join(EXAMPLE, "graph.json"), encoding="utf-8") as f:
        graph = json.load(f)
    graph["robot_name"] = name
    graph["assembly_mesh"] = f"{name}_assembly.3dxml"
    return graph


class _Ext:
    """A SaveAs that writes the example's mesh ``source``."""

    def __init__(self, source):
        self.source = source

    def SaveAs(self, path, *_a):
        shutil.copyfile(self.source, path)
        return True


class _Doc:
    def __init__(self, stem):
        self.Extension = _Ext(os.path.join(EXAMPLE, "meshes", stem + ".3dxml"))


def _fake_extract_into(_sw, _assembly, pkg_dir, meshes_dir, robot_name, _say,
                       _part, **_kw):
    """The extraction's files, written by its own writers."""
    for stem in MESHES:
        out = mesh.mesh_out_path(meshes_dir, stem)
        assert mesh._save_3dxml(_Doc(stem), out)
        mesh._manifest_record(meshes_dir, out, f"{stem}.SLDPRT", "Default")
    export._save_assembly_mesh(
        _Doc("hook_1"), os.path.join(pkg_dir, f"{robot_name}_assembly.3dxml"),
        f"{robot_name}.SLDASM", print)
    export._part_frames_cache_save(pkg_dir, {}, {})
    _cached_file.replace_bytes(
        os.path.join(pkg_dir, export.GRAPH_FILE),
        json.dumps(_example_graph(robot_name)).encode("utf-8"))


class _SolidWorks:
    def __init__(self, **_kw):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def api_batch(self):
        return contextlib.nullcontext()


@pytest.fixture
def fake_sw(tmp_path, monkeypatch):
    temp = tmp_path / "t"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.setattr(mesh, "as_iface", lambda obj, _iface: obj)
    monkeypatch.setattr(export, "as_iface", lambda obj, _iface: obj)
    monkeypatch.setattr(export, "SolidWorks", _SolidWorks)
    monkeypatch.setattr(export, "solidworks_job_lock",
                        lambda **_kw: contextlib.nullcontext())
    monkeypatch.setattr(export, "_extract_into", _fake_extract_into)
    yield
    mesh._TEXTURES_OF.clear()


def _expected(pkg, name):
    return sorted(
        [f"meshes/{m}.3dxml" for m in MESHES]
        + ["meshes/cache_manifest.json", "graph.json",
           "part_frames_cache.json", f"{name}_assembly.3dxml",
           f"urdf/{name}.urdf", f"urdf/{name}.links.json",
           f"urdf/{name}.build_report.json", f"{name}.joints.yaml",
           "package.xml", "CMakeLists.txt"])


def _files(folder):
    return sorted(os.path.relpath(os.path.join(d, f), folder).replace(os.sep, "/")
                  for d, _, fs in os.walk(folder) for f in fs)


@pytest.mark.parametrize("name", ["r", "arm_plate_base_robot"])
def test_every_folder_length_ends_well_or_writes_nothing(name, tmp_path,
                                                         fake_sw, monkeypatch):
    assert len(name) in (1, 20)
    base = tmp_path / "o"
    base.mkdir()
    limit = len(str(base)) + 100
    # the longest file of an export with this name, less the package folder
    need = max(write_room(p) for p in output_room.run_files(
        str(base / name), name, extract=True)) - len(str(base / name))
    first_too_long = None
    for extra in range(limit - len(str(base)) - need - 14,
                       limit - len(str(base)) - need + 14):
        out = os.path.join(str(base), "o" * extra)
        pkg = os.path.join(out, name)
        with monkeypatch.context() as mp:
            path_limit.limit(mp, limit)
            try:
                export.export(os.path.join(str(tmp_path), name + ".SLDASM"),
                              out_dir=out, robot_name=name)
            except OutputFolderTooLong as e:
                assert not os.path.exists(out)        # nothing written
                assert e.over == len(pkg) + need - limit > 0
                assert "LongPathsEnabled" in str(e)
                first_too_long = first_too_long or extra
                continue
        # it ended well, with every file there
        assert first_too_long is None, "a longer folder fitted again"
        assert _files(pkg) == _expected(pkg, name)
        assert len(pkg) + need <= limit
    assert first_too_long is not None


def test_a_normal_export_writes_the_same_files(tmp_path, fake_sw):
    out = str(tmp_path / "out")
    export.export(os.path.join(str(tmp_path), "arm.SLDASM"), out_dir=out,
                  robot_name="arm")
    pkg = os.path.join(out, "arm")
    assert _files(pkg) == _expected(pkg, "arm")
    for stem in MESHES:
        with open(os.path.join(pkg, "meshes", stem + ".3dxml"), "rb") as f, \
                open(os.path.join(EXAMPLE, "meshes", stem + ".3dxml"),
                     "rb") as g:
            assert f.read() == g.read()


def _package(tmp_path, folder, name="arm"):
    pkg = tmp_path / folder / name
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns("cad", "rl"))
    (pkg / "hook_robot.joints.yaml").rename(pkg / f"{name}.joints.yaml")
    (pkg / "graph.json").write_text(json.dumps(_example_graph(name)),
                                    encoding="utf-8", newline="\n")
    return pkg


def test_the_build_alone_stops_with_one_error_line(tmp_path, monkeypatch,
                                                   capsys):
    pkg = _package(tmp_path, "o")
    before = _files(pkg)
    path_limit.limit(monkeypatch, len(str(pkg)) + 20)
    monkeypatch.setattr(sys, "argv", ["build", str(pkg)])
    assert build_cli.main() == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("error: build: ")
    assert "too long" in err[0] and "LongPathsEnabled" in err[0]
    assert _files(pkg) == before


def test_every_file_a_build_writes_was_checked(tmp_path, monkeypatch):
    """A file the build writes that the check did not cover (it, or a file
    no shorter in the same folder) fails here: add it to output_room."""
    pkg = _package(tmp_path, "o")
    checked = []
    real = write_failure.check_room

    def spy(folder, paths, step):
        paths = list(paths)
        checked.extend(os.path.abspath(p) for p in paths)
        return real(folder, paths, step)

    monkeypatch.setattr(write_failure, "check_room", spy)
    monkeypatch.setattr(output_room, "check_room", spy)
    before = set(_files(tmp_path))
    export.build(str(pkg), ros_pkg=True, ros_version=2, isaac=True,
                 mujoco=True)
    written = [os.path.join(str(tmp_path), *f.split("/"))
               for f in _files(tmp_path) if f not in before]
    assert written
    # the one exception: the MuJoCo converter (skrobot's urdf_to_mjcf)
    # names its assets itself while it writes them
    assets = os.path.join("_mjcf", "mjcf", "assets")
    uncovered = [
        f for f in written
        if assets not in os.path.dirname(f) and not any(os.path.dirname(c) == os.path.dirname(f)
                   and write_room(c) >= write_room(f) for c in checked)]
    assert uncovered == []


def test_an_editor_save_asks_the_same_rule(tmp_path, monkeypatch):
    from sw2robot.editor.server import commit

    pkg = _package(tmp_path, "o")
    yml = pkg / "arm.joints.yaml"
    text = yml.read_bytes()
    path_limit.limit(monkeypatch, len(str(pkg)) + 20)
    with pytest.raises(OutputFolderTooLong) as e:
        commit._commit_yaml(str(pkg), str(yml),
                            text.decode("utf-8") + "\n# edited\n", "edit")
    assert e.value.step == "save"
    assert yml.read_bytes() == text
