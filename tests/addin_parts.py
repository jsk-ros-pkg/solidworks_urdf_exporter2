"""A package whose SW2URDF add-in link holds two parts, made in code.

The add-in example ``3_DOF_ARM`` (``tests/fixtures/ros_examples``) with its
end effector picked into ``dist_Link``: the add-in configuration lists both
parts under that link and the end effector's own link is gone.  The other
parts get a material, the end effector none (its mass is SolidWorks'
default-density one).
"""
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "fixtures" / "ros_examples" / (
    "3_DOF_ARM")
NS = "http://schemas.datacontract.org/2004/07/SW2URDF"
#: the link of two parts, its own part and the part folded into it
LINK = "dist_Link"
OWN = "3_DOF_ARM_SEGMENT-2"
FOLDED = "3_DOF_ARM_END_EFFECTOR-1"
#: the folded part's link key (a setting may name it by that)
FOLDED_KEY = "c_3_DOF_ARM_END_EFFECTOR_1"


def _name(link):
    for attr in link.find(f"{{{NS}}}Attributes"):
        if attr.find(f"{{{NS}}}AttributeType").text == "name":
            return attr.find(f"{{{NS}}}Value").text
    return None


def make_package(dst):
    """Write the package's graph.json and meshes into ``dst`` (created);
    the robot is named after ``dst``.

    Parameters
    ----------
    dst : pathlib.Path

    Returns
    -------
    pathlib.Path
        ``dst``.
    """
    dst = Path(dst)
    (dst / "meshes").mkdir(parents=True)
    for mesh in (SOURCE / "meshes").iterdir():
        shutil.copy(mesh, dst / "meshes" / mesh.name)
    graph = json.loads((SOURCE / "graph.json").read_text(encoding="utf-8"))
    ET.register_namespace("", NS)
    root = ET.fromstring(graph["sw2urdf_config_xml"])
    links = {_name(ln): ln for ln in root.iter(f"{{{NS}}}Link")}
    link, effector = links[LINK], links["effector_link"]
    link.find(f"{{{NS}}}SWComponentPIDs").extend(
        list(effector.find(f"{{{NS}}}SWComponentPIDs")))
    link.find(f"{{{NS}}}Children").remove(effector)
    graph["sw2urdf_config_xml"] = ET.tostring(root, encoding="unicode")
    graph["robot_name"] = dst.name
    # the end effector's joint frame and axis went with its link
    graph["coordinate_systems"] = [
        cs for cs in graph["coordinate_systems"]
        if cs["name"] != "Origin_effector_joint"]
    graph["reference_axes"] = [
        ax for ax in graph["reference_axes"]
        if ax["name"] != "Axis_effector_joint"]
    for comp in graph["components"]:
        if comp["name"] != FOLDED:
            comp["material"], comp["density"] = "6061 Alloy", 2700.0
    (dst / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    return dst
