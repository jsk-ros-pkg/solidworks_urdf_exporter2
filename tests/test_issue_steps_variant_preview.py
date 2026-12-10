"""The editor's variant preview against the built robot, by past issues' steps.

Each test runs the reproduction steps of the issue in its name through the
entry point the issue used: the editor's ``/api/collapsed_preview_urdf`` (what
**preview robot** loads) on a copy of a checked-in example, compared with the
CLI build of the same package.
"""

import json
import shutil
import socket
import threading
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@contextmanager
def _editor(pkg):
    """Serve the editor in-process and open ``pkg`` in it.

    Parameters
    ----------
    pkg : pathlib.Path
        The package directory to open.

    Yields
    ------
    str
        The server's base URL.
    """
    from sw2robot.editor import webserver

    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    httpd, port = webserver._bind_free_port(webserver._Handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/open?path={pkg}") as r:
            assert json.loads(r.read())["mode"] == "cad"
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()


def _preview_robot(base, variant):
    """The URDF **preview robot** loads for ``variant``.

    Parameters
    ----------
    base : str
        The editor's base URL.
    variant : str
        The variant name.

    Returns
    -------
    xml.etree.ElementTree.Element
        The preview URDF's ``<robot>``.
    """
    query = urllib.parse.urlencode({"variant": variant})
    with urllib.request.urlopen(
            f"{base}/api/collapsed_preview_urdf?{query}") as r:
        payload = json.loads(r.read())
    assert payload["ok"], payload
    with urllib.request.urlopen(base + payload["urdf"]) as r:
        return ET.fromstring(r.read())


def _canon(el):
    """An element's attributes, or ``None`` when it is absent.

    Parameters
    ----------
    el : xml.etree.ElementTree.Element or None
        The element.

    Returns
    -------
    dict or None
        Its attributes.
    """
    return None if el is None else dict(el.attrib)


# Regression: #312
def test_issue_312_variant_preview_keeps_renamed_links_and_joints(tmp_path):
    """#312: the quadruped renames its links and joints; with nothing to
    collapse, the variant preview is the normal robot (every visual, and each
    renamed joint's name, origin, axis and limits)."""
    from sw2robot.exporter.export import build

    pkg = tmp_path / "quadruped"
    shutil.copytree(EXAMPLES / "quadruped", pkg,
                    ignore=shutil.ignore_patterns("cad"))
    yml = pkg / "quadruped.joints.yaml"
    yml.write_text(yml.read_text(encoding="utf-8")
                   + "\nvariants:\n  v: {}\n", encoding="utf-8")
    build(str(pkg), config_path=str(yml), check_geometry=False)
    normal = ET.parse(pkg / "urdf" / "quadruped.urdf").getroot()

    with _editor(pkg) as base:
        preview = _preview_robot(base, "v")

    assert len(preview.findall(".//visual")) == \
        len(normal.findall(".//visual")) == 9
    assert sorted(x.get("name") for x in preview.findall("link")) == \
        sorted(x.get("name") for x in normal.findall("link"))
    shown = {j.get("name"): j for j in preview.findall("joint")}
    movers = [j for j in normal.findall("joint") if j.get("type") != "fixed"]
    assert len(movers) == 8
    for joint in movers:
        name = joint.get("name")
        assert name in shown, name
        got = shown[name]
        assert got.get("type") == joint.get("type"), name
        for tag in ("parent", "child", "axis", "limit"):
            assert _canon(got.find(tag)) == _canon(joint.find(tag)), (
                name, tag)
        want = _canon(joint.find("origin"))
        have = _canon(got.find("origin"))
        assert set(have) == set(want), name
        for key in want:
            assert [float(v) for v in have[key].split()] == pytest.approx(
                [float(v) for v in want[key].split()], abs=1e-9), (name, key)


@pytest.fixture(scope="module")
def jefy_mirrored(tmp_path_factory):
    """``examples/jefy`` with #402's ``mirror_limbs:`` entry, built normally
    and as its ``modules`` variant."""
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    pkg = tmp_path_factory.mktemp("jefy402") / "jefy"
    shutil.copytree(EXAMPLES / "jefy", pkg,
                    ignore=shutil.ignore_patterns("cad"))
    yml = pkg / "jefy.joints.yaml"
    lines = yml.read_text(encoding="utf-8").splitlines(keepends=True)
    at = next(i for i, line in enumerate(lines) if line.startswith("base:"))
    lines.insert(at + 1, "mirror_limbs: [{root: lid_krs_2, plane: xy, "
                         "rename: {lid: mlid}}]\n")
    yml.write_text("".join(lines), encoding="utf-8")
    build(str(pkg), config_path=str(yml), check_geometry=False)
    build(str(pkg), config_path=str(yml), check_geometry=False,
          variant="modules")
    return pkg


def _link_meshes(robot, link):
    """The visual mesh filenames of one link.

    Parameters
    ----------
    robot : xml.etree.ElementTree.Element
        The URDF's ``<robot>``.
    link : str
        The link name.

    Returns
    -------
    list of str
        Its ``<visual>`` mesh filenames.
    """
    el = next(x for x in robot.findall("link") if x.get("name") == link)
    return [m.get("filename") for m in el.findall("visual/geometry/mesh")]


def _on_disk(pkg, urdf_dir, filename):
    """Resolve a URDF mesh filename to a path in ``pkg``.

    Parameters
    ----------
    pkg : pathlib.Path
        The package directory.
    urdf_dir : pathlib.Path
        The directory the URDF is in.
    filename : str
        The mesh ``filename`` attribute.

    Returns
    -------
    pathlib.Path
        The file it names.
    """
    if filename.startswith("package://"):
        return pkg / filename.split("/", 3)[3]
    return (urdf_dir / filename).resolve()


# Regression: #402
def test_issue_402_variant_preview_keeps_the_mirrored_limb(jefy_mirrored):
    """#402 (mirror part): **preview robot** of the ``modules`` variant has
    the same links as ``build --variant modules``, the mirrored ``mlid_krs_2``
    among them, drawn by a reflected mesh that exists."""
    pkg = jefy_mirrored
    built = ET.parse(pkg / "urdf" / "jefy_modules.urdf").getroot()
    with _editor(pkg) as base:
        preview = _preview_robot(base, "modules")

    built_links = sorted(x.get("name") for x in built.findall("link"))
    assert "mlid_krs_2" in built_links
    assert sorted(x.get("name") for x in preview.findall("link")) == \
        built_links
    for robot in (built, preview):
        meshes = _link_meshes(robot, "mlid_krs_2")
        assert meshes, "the mirrored link has no visual"
        for filename in meshes:
            assert _on_disk(pkg, pkg / "urdf", filename).is_file(), filename
    assert _link_meshes(preview, "mlid_krs_2") == \
        _link_meshes(built, "mlid_krs_2")


def test_canonical_tree_has_the_links_the_variant_build_starts_from(
        jefy_mirrored):
    """The editor's canonical tree (the variant's source it shows) is the
    expanded model ``build --variant`` makes, the mirrored limb included:
    both are built with the package's meshes."""
    import os

    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import expanded_model

    pkg = jefy_mirrored
    graph = GraphState.load(str(pkg / "graph.json"))
    config = jointcfg.load(str(pkg / "jefy.joints.yaml"))
    source = expanded_model(graph, config,
                            meshes_dir=os.path.join(str(pkg), "meshes"))
    want = sorted(c.link_name for c in source.components)
    assert any("mlid" in n for n in want), want
    with _editor(pkg) as base:
        with urllib.request.urlopen(f"{base}/api/canonical_tree") as r:
            tree = json.loads(r.read())
    assert sorted(x["link_name"] for x in tree["links"]) == want



def test_the_editor_builds_its_checks_with_the_package_meshes(
        jefy_mirrored, monkeypatch):
    """The re-root and row checks build the model as the build does, with
    the package's meshes (a mirrored limb and a copy mated through another
    feature depend on them), and a mirrored copy is still no part."""
    from sw2robot.editor import webserver
    from sw2robot.exporter import model as model_mod
    from sw2robot.exporter.jointsdoc import JointsDoc
    from sw2robot.exporter.state import GraphState

    pkg = jefy_mirrored
    meshes = str(pkg / "meshes")
    txt = (pkg / "jefy.joints.yaml").read_text(encoding="utf-8")
    seen = []
    real = model_mod.build_model

    def recording(*args, **kwargs):
        seen.append(kwargs.get("meshes_dir"))
        return real(*args, **kwargs)

    monkeypatch.setattr(model_mod, "build_model", recording)
    parts = webserver._model_parts(str(pkg), txt)
    assert "lid_krs_2" in parts and "mlid_krs_2" not in parts
    webserver._live_rows(str(pkg), txt)
    cfg = webserver._yaml_config(txt)
    webserver._keep_mirror_planes(str(pkg / "graph.json"), cfg,
                                  JointsDoc(txt))
    webserver._move_link_frame_settings(
        JointsDoc(txt + "ports: [{parent: lid_krs_2, name: tip}]\n"),
        GraphState.load(str(pkg / "graph.json")), cfg, meshes_dir=meshes)
    assert seen and all(m == meshes for m in seen), seen
