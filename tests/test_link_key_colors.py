"""A per-link ``colors:`` entry reaches the link it names, and only that link.

Every URDF link carries its canonical key (the component's link name) in its
provenance comment; the exports and the editor resolve a ``colors:`` key to
it through :class:`sw2robot.exporter.linkref.LinkIndex` (issue #462).  Runs
on a copy of the checked-in multi-instance example, whose links are renamed
by ``link_names:`` and whose instances share one mesh per part.
"""

import json
import re
import shutil
import socket
import threading
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "quadruped"
YAML = "quadruped.joints.yaml"
RED = "#ff0000"
RED_RGBA = "1 0 0 1"
# a renamed link and its component key; the other instances share its mesh
RENAMED, RENAMED_KEY = "front_right_thigh", "thigh_2"
FIRST, FIRST_KEY = "front_left_thigh", "thigh_1"
# the child made fixed, so merge_fixed folds this renamed link into its parent
FOLDED, FOLDED_KEY, FOLDED_INTO = "rear_left_shin", "shin_3", "rear_left_thigh"


def _parser():
    return ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))


@pytest.fixture(scope="module")
def _built(tmp_path_factory):
    if not (EXAMPLE / "graph.json").is_file():
        pytest.skip("missing example")
    from sw2robot.exporter.export import build

    pkg = tmp_path_factory.mktemp("keys") / "quadruped"
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns("cad"))
    config = pkg / YAML
    txt = config.read_text(encoding="utf-8")
    fixed = txt.replace(f"    child:  {FOLDED_KEY}\n    type:   revolute\n"
                        "    lower: -2.5\n    upper: 2.5\n",
                        f"    child:  {FOLDED_KEY}\n    type:   fixed\n", 1)
    assert fixed != txt
    config.write_text(fixed, encoding="utf-8")
    build(str(pkg), config_path=str(config), check_geometry=False)
    return pkg


@pytest.fixture
def pkg(_built, tmp_path):
    out = tmp_path / "quadruped"
    shutil.copytree(_built, out)
    return out


@pytest.fixture
def server(pkg):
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


def _post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 method="POST")
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def _get(base, path):
    with urllib.request.urlopen(base + path) as r:
        return json.loads(r.read())


def _colors(pkg):
    cfg = yaml.safe_load((pkg / YAML).read_text(encoding="utf-8"))
    return cfg.get("colors") or {}


def _set_colors(pkg, colors):
    cfg_txt = (pkg / YAML).read_text(encoding="utf-8")
    cfg_txt += "colors:\n" + "".join(f"  {k}: '{v}'\n"
                                     for k, v in colors.items())
    (pkg / YAML).write_text(cfg_txt, encoding="utf-8")


def _ros_visuals(pkg, merge_fixed):
    """``[(link, mesh file, rgba)]`` of the ROS package's visuals (STL, so
    each visual carries its colour as a URDF material)."""
    from sw2robot.exporter.ros_export import build_ros_description

    files = dict(build_ros_description(
        str(pkg), "quadruped", ctx_fmt=(("visual", "stl"),
                                        ("collision", "stl")),
        colors=_colors(pkg), merge_fixed=merge_fixed))
    urdf = next(v for k, v in files.items() if k.endswith(".urdf"))
    root = ET.fromstring(urdf)
    out = []
    for link in root.findall("link"):
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh").get("filename")
            color = vis.find("material/color")
            out.append((link.get("name"), mesh,
                        color.get("rgba") if color is not None else None))
    return out


def _red(rgba):
    return rgba is not None and [float(v) for v in rgba.split()] == [1, 0, 0, 1]


def _mjcf_red_geoms(pkg, tmp_path):
    """``[(body, mesh)]`` of the MuJoCo package's red visual geoms."""
    from sw2robot.exporter.mjcf_export import write_mjcf_package

    out_dir = write_mjcf_package(str(pkg), "quadruped", str(tmp_path),
                                 colors=_colors(pkg))
    root = ET.parse(Path(out_dir) / "mjcf" / "quadruped.xml").getroot()
    red = []
    for body in root.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("rgba") and _red(geom.get("rgba")):
                red.append((body.get("name"), geom.get("mesh")))
    return red


def test_every_link_is_stamped_with_its_component_key(_built):
    from sw2robot.exporter.linkref import link_key
    from sw2robot.exporter.state import GraphState

    root = ET.parse(_built / "urdf" / "quadruped.urdf", _parser()).getroot()
    keys = [link_key(link) for link in root.findall("link")]
    assert len(keys) == len(set(keys))
    comps = {c.link_name for c in
             GraphState.load(str(_built / "graph.json")).components}
    assert set(keys) == comps
    stamped = {link.get("name"): re.search(
        r'key="([^"]*)"', "".join(c.text for c in link
                                  if c.tag is ET.Comment)).group(1)
        for link in root.findall("link")}
    assert stamped[RENAMED] == RENAMED_KEY
    assert stamped["base_link"] == "body_1"


def test_editor_colour_on_a_renamed_link_reaches_only_that_link(
        server, pkg, tmp_path):
    reply = _post(server, "/api/set_color", {"link": RENAMED, "color": RED})
    assert reply["link"] == RENAMED_KEY
    assert _colors(pkg) == {RENAMED_KEY: RED}
    # the viewer reads it back by its link name after a reload
    comps = _get(server, "/api/components")
    assert comps["colors"] == {RENAMED: RED}
    assert comps["links"][RENAMED]["color"] == RED

    for merge_fixed in (False, True):
        visuals = _ros_visuals(pkg, merge_fixed)
        red = [(link, mesh) for link, mesh, rgba in visuals if _red(rgba)]
        assert [link for link, _mesh in red] == [RENAMED], (merge_fixed, red)
    assert [body for body, _mesh in _mjcf_red_geoms(pkg, tmp_path)] \
        == [RENAMED]


def test_editor_colour_on_a_folded_renamed_link(server, pkg, tmp_path):
    _post(server, "/api/set_color", {"link": FOLDED, "color": RED})
    assert _colors(pkg) == {FOLDED_KEY: RED}
    assert _get(server, "/api/components")["colors"] == {FOLDED: RED}

    red = [(link, mesh) for link, mesh, rgba in _ros_visuals(pkg, True)
           if _red(rgba)]
    # folded into its parent: only its own block, not the parent's
    assert len(red) == 1 and red[0][0] == FOLDED_INTO, red
    assert "shin" in red[0][1]
    red = _mjcf_red_geoms(pkg, tmp_path)
    assert len(red) == 1 and "shin" in red[0][1], red


def test_first_instance_key_does_not_reach_the_other_instances(pkg, tmp_path):
    # its key is also the base name of the mesh all four instances share
    _set_colors(pkg, {FIRST_KEY: RED})
    red = [link for link, _mesh, rgba in _ros_visuals(pkg, False)
           if _red(rgba)]
    assert red == [FIRST]
    assert [body for body, _mesh in _mjcf_red_geoms(pkg, tmp_path)] \
        == [FIRST]


def test_output_name_key_resolves_with_a_note(pkg, capsys):
    _set_colors(pkg, {RENAMED: RED})
    red = [link for link, _mesh, rgba in _ros_visuals(pkg, False)
           if _red(rgba)]
    assert red == [RENAMED]
    out = capsys.readouterr().out
    assert f"'{RENAMED}' is the URDF name of link '{RENAMED_KEY}'" in out


def _index(urdf):
    from sw2robot.exporter.linkref import LinkIndex
    return LinkIndex.from_urdf(ET.fromstring(urdf, _parser()))


_SHARED = """<robot name="r">
  <link name="base_link">
    <!-- sw2robot key="body_1" -->
    <visual><geometry><mesh filename="../meshes/body.stl"/></geometry></visual>
  </link>
  <link name="left">
    <!-- sw2robot key="arm_1" -->
    <visual><geometry><mesh filename="../meshes/arm.stl"/></geometry></visual>
  </link>
  <link name="right">
    <!-- sw2robot key="arm_2" -->
    <visual><geometry><mesh filename="../meshes/arm.stl"/></geometry></visual>
  </link>
  <link name="arm_1_x">
    <!-- sw2robot key="tip_1" -->
  </link>
</robot>
"""


def test_shared_mesh_key_warns_and_applies_nowhere():
    index = _index(_SHARED)
    key, note = index.resolve("arm")
    assert key is None and "arm_1" in note and "arm_2" in note
    lines = []
    assert index.resolve_map({"arm": RED}, "colors", lines.append) == {}
    assert len(lines) == 1 and "WARN" in lines[0]


def test_resolver_rules():
    index = _index(_SHARED)
    assert index.resolve("arm_1") == ("arm_1", None)
    key, note = index.resolve("base_link")
    assert key == "body_1" and "use 'body_1'" in note
    key, note = index.resolve("body")            # a mesh only one link uses
    assert key == "body_1" and "mesh" in note
    assert index.resolve("ar")[0] is None         # no substring matching
    # an exact key wins over another link's URDF name
    clash = _SHARED.replace('name="arm_1_x"', 'name="arm_2_x"').replace(
        'name="right"', 'name="arm_1"')
    assert _index(clash).resolve("arm_1") == ("arm_1", None)
    # and an entry under the key wins over one reaching it another way
    assert index.resolve_map({"left": "#000000", "arm_1": RED}, "colors",
                             None) == {"arm_1": RED}
