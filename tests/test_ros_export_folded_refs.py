"""The ROS export ships everything its URDF names: a ``<gazebo reference>``
block follows a link folded away (merge fixed links, a mass-only link) and
a ``<material>``'s texture of the package's own is copied with its URL
rewritten, as the meshes are."""
import xml.etree.ElementTree as ET

import pytest

_BOX = '<visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual>'
_INERTIAL = ('<inertial><mass value="1"/><inertia ixx="0.01" ixy="0" '
             'ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>')

_SENSOR_URDF = f"""<?xml version="1.0"?>
<robot name="demo">
  <link name="base">{_BOX}{_INERTIAL}</link>
  <link name="arm">{_BOX}{_INERTIAL}</link>
  <link name="plate">{_BOX}{_INERTIAL}</link>
  <joint name="base__arm" type="revolute">
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <parent link="base"/><child link="arm"/>
    <axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
  <joint name="plate_joint" type="fixed">
    <origin xyz="0.1 0 0.05" rpy="0 0 0"/>
    <parent link="base"/><child link="plate"/>
  </joint>
  <gazebo reference="plate">
    <mu1>0.5</mu1>
    <sensor type="camera" name="front_camera"><update_rate>10</update_rate></sensor>
  </gazebo>
  <gazebo reference="plate_joint"><preserveFixedJoint>true</preserveFixedJoint></gazebo>
  <gazebo reference="arm"><mu1>0.9</mu1></gazebo>
</robot>
"""


def _package(tmp_path, urdf, name="demo"):
    pkg = tmp_path / name
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "urdf" / f"{name}.urdf").write_text(urdf, encoding="utf-8")
    return pkg


def _urdf(files):
    return ET.fromstring(next(data for arc, data in files
                              if arc.endswith(".urdf")))


@pytest.mark.parametrize("how", ["merge_fixed", "mass_only"])
def test_a_gazebo_block_follows_its_folded_link(tmp_path, capsys, how):
    from sw2robot.exporter.ros_export import build_ros_description

    pkg = _package(tmp_path, _SENSOR_URDF)
    kwargs = ({"merge_fixed": True} if how == "merge_fixed"
              else {"mass_only": {"plate"}})
    root = _urdf(build_ros_description(str(pkg), "demo", ros_version=2,
                                       zero_origins=False, **kwargs))
    links = {el.get("name") for el in root.findall("link")}
    assert "plate" not in links
    refs = [el.get("reference") for el in root.findall("gazebo")]
    assert set(refs) <= links, refs
    (block,) = [el for el in root.findall("gazebo")
                if el.find("sensor") is not None]
    assert block.get("reference") == "base"
    pose = [float(v) for v in block.find("sensor/pose").text.split()]
    assert pose == pytest.approx([0.1, 0, 0.05, 0, 0, 0])
    # a property of the folded link would apply to all of base: dropped
    assert block.find("mu1") is None
    # the kept link's own block is untouched
    (arm,) = [el for el in root.findall("gazebo")
              if el.get("reference") == "arm"]
    assert arm.findtext("mu1") == "0.9"
    out = capsys.readouterr().out
    assert "<mu1> dropped" in out
    assert "'plate_joint'" in out and "folded away" in out


def test_without_a_fold_the_gazebo_blocks_stay(tmp_path):
    from sw2robot.exporter.ros_export import build_ros_description

    pkg = _package(tmp_path, _SENSOR_URDF)
    root = _urdf(build_ros_description(str(pkg), "demo", zero_origins=False))
    assert sorted(el.get("reference") for el in root.findall("gazebo")) == \
        ["arm", "plate", "plate_joint"]
    (block,) = [el for el in root.findall("gazebo")
                if el.get("reference") == "plate"]
    assert block.find("sensor/pose") is None and block.findtext("mu1") == "0.5"


_TEXTURE_URDF = """<?xml version="1.0"?>
<robot name="texbox">
  <material name="skin"><color rgba="1 1 1 1"/>
    <texture filename="package://texbox/textures/red.png"/></material>
  <link name="base"><visual><geometry><box size="0.1 0.1 0.1"/></geometry>
    <material name="skin"/></visual></link>
  <link name="arm"><visual><geometry><box size="0.1 0.1 0.1"/></geometry>
    <material name="paint"><color rgba="1 1 1 1"/>
      <texture filename="package://texbox/textures/red.png"/></material>
  </visual></link>
  <link name="plate"><visual><geometry><box size="0.1 0.1 0.1"/></geometry>
    <material name="other"><texture filename="package://elsewhere/t.png"/>
    </material></visual></link>
  <joint name="base__arm" type="fixed">
    <parent link="base"/><child link="arm"/></joint>
  <joint name="base__plate" type="fixed">
    <parent link="base"/><child link="plate"/></joint>
</robot>
"""


@pytest.mark.parametrize("ros_version", [1, 2])
def test_a_material_texture_is_shipped_with_the_package(tmp_path, ros_version):
    from sw2robot.exporter.ros_export import build_ros_description

    pkg = _package(tmp_path, _TEXTURE_URDF, name="texbox")
    (pkg / "textures").mkdir()
    (pkg / "textures" / "red.png").write_bytes(b"\x89PNG red")
    files = build_ros_description(str(pkg), "texbox", ros_version=ros_version)
    members = dict(files)
    assert members["texbox_description/textures/red.png"] == b"\x89PNG red"
    assert [arc for arc, _ in files].count(
        "texbox_description/textures/red.png") == 1
    textures = [el.get("filename") for el in _urdf(files).iter("texture")]
    assert sorted(textures) == [
        "package://elsewhere/t.png",          # another package's: left
        "package://texbox_description/textures/red.png",
        "package://texbox_description/textures/red.png"]
    cmake = members["texbox_description/CMakeLists.txt"].decode()
    assert "textures" in cmake


def test_a_missing_texture_fails_the_export(tmp_path):
    from sw2robot.exporter.ros_export import build_ros_description

    pkg = _package(tmp_path, _TEXTURE_URDF, name="texbox")
    with pytest.raises(RuntimeError, match=r"red\.png"):
        build_ros_description(str(pkg), "texbox")


def test_the_output_gate_names_a_texture_the_package_lacks():
    from sw2robot.exporter.output_gate import OutputInvalid, require_valid_files

    urdf = ('<robot name="p"><material name="skin"><texture '
            'filename="package://p/textures/a.png"/></material>'
            '<link name="base"/></robot>')
    with pytest.raises(OutputInvalid, match="texture"):
        require_valid_files([("p/urdf/p.urdf", urdf.encode())])
    require_valid_files([("p/urdf/p.urdf", urdf.encode()),
                         ("p/textures/a.png", b"x")])


# --------------------------------------------------------------- the editor
# The editor folds a plain URDF's links itself (the mass-only links when it
# renders the URDF, every fixed child for the merged view) before the
# exporter sees it; the blocks follow there too.
def _free_port():
    import socket
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _get(base, path):
    import urllib.request
    with urllib.request.urlopen(base + path) as r:
        return r.read()


def _post(base, path, body):
    import json
    import urllib.request
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


@pytest.fixture
def editor(tmp_path):
    import json
    import threading

    from sw2robot.editor import webserver

    pkg = tmp_path / "demo"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "urdf" / "demo.urdf").write_text(_SENSOR_URDF, encoding="utf-8",
                                            newline="\n")
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        info = json.loads(_get(base, f"/api/open?path={pkg}"))
        assert info["mode"] == "urdf"
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


def _assert_sensor_on_base(text):
    root = ET.fromstring(text)       # the xacro's are inside a macro
    links = {el.get("name") for el in root.iter("link")}
    assert {"base", "arm"} <= links and "plate" not in links
    blocks = list(root.iter("gazebo"))
    (block,) = [el for el in blocks if el.find("sensor") is not None]
    assert block.get("reference") == "base"
    pose = [float(v) for v in block.find("sensor/pose").text.split()]
    assert pose == pytest.approx([0.1, 0, 0.05, 0, 0, 0])
    refs = {el.get("reference") for el in blocks} - {None}
    assert refs <= links, refs


def test_editor_mass_only_link_export_moves_its_gazebo_block(editor):
    import io
    import zipfile

    code, reply = _post(editor, "/api/set_types",
                        {"changes": [{"child": "plate", "type": "mass_only"}]})
    assert code == 200, reply
    zf = zipfile.ZipFile(io.BytesIO(
        _get(editor, "/api/export/zip?target=ros&ros=2")))
    names = zf.namelist()
    urdf = next(n for n in names if n.endswith(".urdf"))
    xacro = next(n for n in names if n.endswith(".urdf.xacro"))
    _assert_sensor_on_base(zf.read(urdf))
    # the xacro names its links with ${prefix}; read it as plain XML
    _assert_sensor_on_base(zf.read(xacro).decode("utf-8")
                           .replace("${prefix}", ""))


def test_editor_merged_urdf_moves_the_gazebo_block(editor):
    import json

    info = json.loads(_get(editor, "/api/info"))
    _assert_sensor_on_base(_get(editor, info["urdf"] + "?merged=1"))


def test_every_fold_goes_through_fold_fixed_links():
    """Only :func:`fold_fixed_links` calls skrobot's ``merge_fixed_links``:
    a fold of its own elsewhere would leave the blocks behind again."""
    import ast
    from pathlib import Path

    import sw2robot

    class Calls(ast.NodeVisitor):
        def __init__(self, rel):
            self.rel, self.stack, self.found = rel, [None], []

        def visit_FunctionDef(self, node):
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
            if name in ("merge_fixed_links", "merge_fixed_links_file"):
                self.found.append((self.rel, self.stack[-1]))
            self.generic_visit(node)

    pkg = Path(sw2robot.__file__).parent
    found = []
    for path in sorted(pkg.rglob("*.py")):
        visitor = Calls(path.relative_to(pkg).as_posix())
        visitor.visit(ast.parse(path.read_text(encoding="utf-8")))
        found += visitor.found
    assert found == [("exporter/ros_export.py", "fold_fixed_links")], found
