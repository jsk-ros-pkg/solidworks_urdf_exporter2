"""An unreadable package file is never read as a missing one.

Each reader below used to turn a file it could not parse into "there is
none" (no colours, no frame-only links, no mass-only links, no URDF masses),
so the page or the exported robot was wrong without a word.  A missing file
still reads as empty; a broken one raises, or is reported, naming the file.
"""
import pytest

from sw2robot.editor import autoinit
from sw2robot.editor.server import package as pkg
from sw2robot.editor.server.urdf_mode import _sw2urdf_status
from sw2robot.exporter import ros_export
from sw2robot.exporter.jointcfg import ConfigError

URDF_REL = "urdf/bot.urdf"

GOOD_URDF = """<robot name="bot">
  <link name="base"><inertial><mass value="1.0"/>
    <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial></link>
  <link name="arm"/>
  <joint name="j" type="revolute"><parent link="base"/><child link="arm"/>
    <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>
"""


@pytest.fixture
def pkg_dir(tmp_path):
    (tmp_path / "urdf").mkdir()
    (tmp_path / URDF_REL).write_text(GOOD_URDF, encoding="utf-8")
    return tmp_path


def _yaml(pkg_dir):
    return pkg_dir / "bot.joints.yaml"


# --- joints.yaml -------------------------------------------------------------

JOINT_CFG_READERS = [
    pkg._read_colors, pkg._read_frame_only, pkg._read_mirror_limbs,
    pkg._load_joint_cfg,
]


@pytest.mark.parametrize("reader", JOINT_CFG_READERS)
def test_missing_joints_yaml_reads_as_empty(pkg_dir, reader):
    assert not reader(str(pkg_dir), URDF_REL)


@pytest.mark.parametrize("text", ["colors: [unclosed\n",
                                  "colors: {}\ncolors: {}\n",
                                  "- base\n- arm\n"])
@pytest.mark.parametrize("reader", JOINT_CFG_READERS)
def test_broken_joints_yaml_names_the_file(pkg_dir, reader, text):
    _yaml(pkg_dir).write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=r"bot\.joints\.yaml"):
        reader(str(pkg_dir), URDF_REL)


def test_valid_joints_yaml_still_reads(pkg_dir):
    _yaml(pkg_dir).write_text(
        "colors: {arm: '#ff0000'}\nframe_only: [plate]\n"
        "mirror_limbs: [{root: arm}]\n", encoding="utf-8")
    d = str(pkg_dir)
    assert pkg._read_colors(d, URDF_REL) == {"arm": "#ff0000"}
    assert pkg._read_frame_only(d, URDF_REL) == {"plate"}
    assert pkg._read_mirror_limbs(d, URDF_REL) == [{"root": "arm"}]


def test_broken_joint_reviewed_text_is_refused():
    assert pkg._joint_reviewed_ids("") == {}
    with pytest.raises(ConfigError, match=r"joints\.yaml"):
        pkg._joint_reviewed_ids("joint_reviewed: [unclosed\n")


def test_default_mass_check_refuses_a_broken_graph(pkg_dir):
    (pkg_dir / "graph.json").write_text("{", encoding="utf-8")
    with pytest.raises(pkg.PackageFileError, match=r"graph\.json"):
        pkg._default_mass_links(str(pkg_dir), URDF_REL)


def test_sw2urdf_status_reports_a_broken_joints_yaml(pkg_dir):
    _yaml(pkg_dir).write_text("sw2urdf_config: [unclosed\n", encoding="utf-8")
    st = _sw2urdf_status(str(pkg_dir), URDF_REL)
    assert "bot.joints.yaml" in st["error"]
    assert st["mode"] == "auto"


def test_sw2urdf_status_reports_a_broken_graph(pkg_dir):
    (pkg_dir / "graph.json").write_text("{", encoding="utf-8")
    st = _sw2urdf_status(str(pkg_dir), URDF_REL)
    assert "graph.json" in st["error"]


def test_sw2urdf_status_without_problems_has_no_error(pkg_dir):
    _yaml(pkg_dir).write_text("sw2urdf_config: off\n", encoding="utf-8")
    assert "error" not in _sw2urdf_status(str(pkg_dir), URDF_REL)


# --- the built URDF ----------------------------------------------------------

URDF_READERS = [
    pkg._urdf_link_names, pkg._urdf_link_masses, pkg._urdf_link_inertials,
    pkg._urdf_link_mesh_bytes, pkg._joint_notes_from_urdf,
    pkg._joint_drives_from_urdf, pkg._link_mirror_sources,
    pkg._urdf_child_joint_types, pkg._links_without_inertial,
    pkg._parse_urdf,
]


@pytest.mark.parametrize("reader", URDF_READERS)
def test_broken_urdf_names_the_file(pkg_dir, reader):
    (pkg_dir / URDF_REL).write_text("<robot><link name='base'>",
                                    encoding="utf-8")
    with pytest.raises(pkg.PackageFileError, match=r"bot\.urdf"):
        reader(str(pkg_dir), URDF_REL)


@pytest.mark.parametrize("reader", URDF_READERS)
def test_missing_urdf_reads_as_empty(pkg_dir, reader):
    (pkg_dir / URDF_REL).unlink()
    got = reader(str(pkg_dir), URDF_REL)
    assert not got or got == ({}, [])


def test_good_urdf_still_reads(pkg_dir):
    d = str(pkg_dir)
    assert pkg._urdf_link_names(d, URDF_REL) == ["base", "arm"]
    assert pkg._urdf_link_masses(d, URDF_REL) == {"base": 1.0}
    assert pkg._urdf_child_joint_types(d, URDF_REL) == {"arm": "revolute"}
    assert pkg._links_without_inertial(d, URDF_REL) == ["arm"]
    assert pkg._parse_urdf(d, URDF_REL)["root_link"] == "base"


# --- the ROS export's sidecars -----------------------------------------------

def test_mass_only_sidecar(tmp_path):
    assert ros_export._read_mass_only(str(tmp_path)) == set()
    side = tmp_path / "mass_only.yaml"
    side.write_text("- plate\n", encoding="utf-8")
    assert ros_export._read_mass_only(str(tmp_path)) == {"plate"}
    for bad in ("- [unclosed\n", "plate: 1\n"):
        side.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError, match=r"mass_only\.yaml"):
            ros_export._read_mass_only(str(tmp_path))


def test_loop_closures_sidecar(tmp_path):
    assert ros_export._read_loop_closures(str(tmp_path)) is None
    side = tmp_path / "loop_closures.yaml"
    side.write_text("closures: []\n", encoding="utf-8")
    assert ros_export._read_loop_closures(str(tmp_path)) is None
    side.write_text("closures: [{a: arm}]\n", encoding="utf-8")
    assert ros_export._read_loop_closures(str(tmp_path)) == {
        "closures": [{"a": "arm"}]}
    for bad in ("closures: [unclosed\n", "- arm\n"):
        side.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError, match=r"loop_closures\.yaml"):
            ros_export._read_loop_closures(str(tmp_path))


def test_package_manifest(tmp_path):
    d = tmp_path / "bot_pkg"
    d.mkdir()
    assert ros_export._own_pkg_names(str(d)) == {"bot_pkg"}
    (d / "package.xml").write_text(
        "<package><name>bot_description</name></package>", encoding="utf-8")
    assert ros_export._own_pkg_names(str(d)) == {"bot_pkg", "bot_description"}
    (d / "package.xml").write_text("<package><name>", encoding="utf-8")
    with pytest.raises(ValueError, match=r"package\.xml"):
        ros_export._own_pkg_names(str(d))


# --- the collision preview ---------------------------------------------------

def test_unreadable_collision_preview_is_reported(tmp_path, caplog):
    (tmp_path / "arm.glb").write_bytes(b"not a glb")
    with caplog.at_level("WARNING", logger="sw2robot.editor.autoinit"):
        assert autoinit.load_collision_parts(str(tmp_path), ["arm"]) == {}
    assert "arm.glb" in caplog.text

