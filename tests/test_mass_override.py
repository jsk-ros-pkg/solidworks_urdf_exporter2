"""Per-link target-mass override (issue #29): a `masses:` block (mirroring
`densities:`) rescales a link's inertial to an exact weight.  Covers the
rescale_inertial_to_mass helper, the urdf_writer consumption, the build_model
config parsing + mutual-exclusivity with a density override, and an end-to-end
build() through joints.yaml."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml


def _eye():
    return list(np.eye(4).flatten())


# ---------------------------------------------------------------- rescale helper

def test_rescale_inertial_to_mass_scales_mass_and_tensor_keeps_com():
    from skrobot.utils.inertia import rescale_inertial_to_mass
    info = {"mass": 2.0, "com": [0.1, -0.2, 0.3],
            "inertia": (3.0, 0.5, 0.0, 4.0, 0.0, 5.0), "method": "solidworks"}
    out = rescale_inertial_to_mass(info, 6.0)          # factor 3
    assert out["mass"] == 6.0
    assert np.allclose(out["com"], [0.1, -0.2, 0.3])          # com unchanged
    assert np.allclose(out["inertia"], (9.0, 1.5, 0.0, 12.0, 0.0, 15.0))
    assert out["method"] == "solidworks->mass"
    # original dict is not mutated
    assert info["mass"] == 2.0 and info["method"] == "solidworks"


def test_rescale_inertial_to_mass_noop_on_bad_input():
    from skrobot.utils.inertia import rescale_inertial_to_mass
    assert rescale_inertial_to_mass(None, 5.0) is None
    bad = {"mass": 0.0, "com": [0, 0, 0], "inertia": (1, 0, 0, 1, 0, 1),
           "method": "x"}
    assert rescale_inertial_to_mass(bad, 5.0) is bad          # zero base mass -> unchanged
    good = {"mass": 1.0, "com": [0, 0, 0], "inertia": (1, 0, 0, 1, 0, 1),
            "method": "x"}
    assert rescale_inertial_to_mass(good, 0.0) is good        # non-positive target -> unchanged


# ---------------------------------------------------------------- urdf writer

def _model_with_sw(mass_target=None):
    from sw2robot.exporter.model import Component, RobotModel
    c = Component(name="Part-1", link_name="base_link", part_path=None,
                  is_subassembly=False, world=np.eye(4), fixed=True, dof=0,
                  sw_mass=2.0, sw_com=[0.0, 0.0, 0.1],
                  sw_inertia=[0.2, 0.0, 0.0, 0.3, 0.0, 0.4],
                  mass_target=mass_target)
    return RobotModel(name="demo", components=[c], joints=[],
                      base_link="base_link")


def test_writer_rescales_solidworks_inertial_to_target_mass(tmp_path):
    from sw2robot.exporter import urdf_writer
    out = tmp_path / "urdf" / "demo.urdf"
    urdf_writer.write_urdf(_model_with_sw(mass_target=6.0), str(out))  # factor 3
    inertial = ET.parse(out).getroot().find("link/inertial")
    assert np.isclose(float(inertial.find("mass").get("value")), 6.0)
    # com is unchanged by a mass rescale
    assert np.allclose(
        [float(x) for x in inertial.find("origin").get("xyz").split()],
        [0.0, 0.0, 0.1])
    inr = inertial.find("inertia")
    assert np.isclose(float(inr.get("ixx")), 0.6)   # 0.2 * 3
    assert np.isclose(float(inr.get("izz")), 1.2)   # 0.4 * 3


def test_writer_rescales_placeholder_when_no_geometry(tmp_path):
    """With no sw values and no mesh the inertial falls to the placeholder; a
    target mass still rescales it, so the URDF carries the requested weight."""
    from sw2robot.exporter import urdf_writer
    from sw2robot.exporter.model import Component, RobotModel
    c = Component(name="P-1", link_name="base_link", part_path=None,
                  is_subassembly=False, world=np.eye(4), fixed=True, dof=0,
                  mass_target=0.5)
    model = RobotModel(name="demo", components=[c], joints=[],
                       base_link="base_link")
    out = tmp_path / "urdf" / "demo.urdf"
    urdf_writer.write_urdf(model, str(out))
    inertial = ET.parse(out).getroot().find("link/inertial")
    assert np.isclose(float(inertial.find("mass").get("value")), 0.5)


# ---------------------------------------------------------------- build_model

def _graph(comp_states, robot="r"):
    from sw2robot.exporter.state import GraphState
    return GraphState(robot_name=robot, source_assembly="x.SLDASM",
                      components=comp_states)


def test_build_model_masses_sets_target_and_wins_over_density():
    """A `masses:` entry sets mass_target; when the same link ALSO has a
    `densities:` override, mass wins and density_override is cleared."""
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import ComponentState
    comps = [
        ComponentState(name="base", link_name="base", world=_eye(), fixed=True,
                       sw_mass=1.0, sw_com=[0, 0, 0], sw_inertia=[1, 0, 0, 1, 0, 1]),
        ComponentState(name="pcb", link_name="pcb", world=_eye(),
                       sw_mass=0.2, sw_com=[0, 0, 0],
                       sw_inertia=[1, 0, 0, 1, 0, 1]),
    ]
    config = {
        "base": "base",
        "joints": [{"parent": "base", "child": "pcb", "type": "fixed"}],
        "densities": {"pcb": 1500.0},
        "masses": {"pcb": 0.75},
    }
    model = build_model(_graph(comps), config=config)
    pcb = next(c for c in model.components if c.link_name == "pcb")
    assert pcb.mass_target == 0.75
    assert pcb.density_override is False     # mass wins over the density override


def test_build_model_masses_unknown_or_invalid_stops():
    import pytest

    from sw2robot.exporter.jointcfg import ConfigError
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import ComponentState
    comps = [ComponentState(name="base", link_name="base", world=_eye(),
                            fixed=True, sw_mass=1.0, sw_com=[0, 0, 0],
                            sw_inertia=[1, 0, 0, 1, 0, 1])]
    # a key naming no link and no part is not dropped with a warning
    with pytest.raises(ConfigError, match="masses: 'nope' names no link"):
        build_model(_graph(comps), config={"masses": {"nope": 1.0}})
    # a value the URDF cannot carry is not dropped with a warning
    for bad in (-3.0, "heavy"):
        with pytest.raises(ConfigError, match="masses: 'base'"):
            build_model(_graph(comps), config={"masses": {"base": bad}})


# ---------------------------------------------------------------- end-to-end build

def test_build_masses_block_sets_urdf_mass(tmp_path):
    """Through build(): a joints.yaml `masses:` block yields the exact <mass>
    in the working URDF (rescaled from the SW-native value)."""
    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import ComponentState, GraphState

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    graph = GraphState(
        robot_name="demo", source_assembly="x.SLDASM",
        components=[
            ComponentState(name="base", link_name="base", world=_eye(),
                           fixed=True, sw_mass=1.0, sw_com=[0, 0, 0],
                           sw_inertia=[1, 0, 0, 1, 0, 1]),
            ComponentState(name="pcb", link_name="pcb", world=_eye(),
                           sw_mass=0.2, sw_com=[0, 0, 0],
                           sw_inertia=[2, 0, 0, 2, 0, 2]),
        ])
    graph.save(str(pkg / "graph.json"))
    cfg = pkg / "demo.joints.yaml"
    cfg.write_text(yaml.safe_dump({
        "base": "base",
        "joints": [{"parent": "base", "child": "pcb", "type": "fixed"}],
        "masses": {"pcb": 0.8},          # from sw_mass 0.2 -> factor 4
    }))
    build(str(pkg), config_path=str(cfg))

    root = ET.parse(pkg / "urdf" / "demo.urdf").getroot()
    pcb = next(ln for ln in root.findall("link") if ln.get("name") == "pcb")
    inertial = pcb.find("inertial")
    assert np.isclose(float(inertial.find("mass").get("value")), 0.8)
    inr = inertial.find("inertia")
    assert np.isclose(float(inr.get("ixx")), 8.0)      # 2 * 4


# -------------------------------------------- SW mass-override flag (Part B)

def test_sw_mass_overridden_reads_override_flags():
    from sw2robot.exporter.model import _sw_mass_overridden

    class OverrideMass:
        OverrideMass = True
    assert _sw_mass_overridden(OverrideMass()) is True

    class OverrideCom:              # a different interface's flag name
        OverrideCenterOfMass = True
    assert _sw_mass_overridden(OverrideCom()) is True

    class NoOverride:
        OverrideMass = False
        OverrideCenterOfMass = False
        OverrideMomentsOfInertia = False
    assert _sw_mass_overridden(NoOverride()) is False

    class OlderInterface:           # none of the attributes present
        pass
    assert _sw_mass_overridden(OlderInterface()) is False


# -------------------------------------------- default-mass detection (Part B)

def _write_pkg(tmp_path, comp_states, cfg):
    from sw2robot.exporter.state import GraphState
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    GraphState(robot_name="demo", source_assembly="x.SLDASM",
               components=comp_states).save(str(pkg / "graph.json"))
    if cfg is not None:
        (pkg / "demo.joints.yaml").write_text(yaml.safe_dump(cfg))
    return pkg


def test_default_mass_links_flags_unset_and_default_density(tmp_path):
    from sw2robot.editor.webserver import _default_mass_links
    from sw2robot.exporter.state import ComponentState
    comps = [
        # assigned material, non-default density -> OK
        ComponentState(name="Base", link_name="base", world=_eye(),
                       material="ABS", density=1040.0),
        # no material at all -> flagged
        ComponentState(name="NoMat", link_name="nomat", world=_eye()),
        # no material name but SW default density ~1000 -> flagged
        ComponentState(name="Def", link_name="defdens", world=_eye(),
                       density=1000.0),
        # a named material that happens to sit at ~1000 -> flagged too (the
        # "also flag ~1000" rule accepts this false-positive)
        ComponentState(name="Water", link_name="water", world=_eye(),
                       material="Water", density=1000.0),
    ]
    pkg = _write_pkg(tmp_path, comps, {"base": "base"})
    flagged = _default_mass_links(str(pkg), "urdf/demo.urdf")
    assert flagged == {"nomat", "defdens", "water"}


def test_default_mass_links_respects_resolutions(tmp_path):
    """SW mass override, an editor density/mass override, and an explicit
    acknowledgement each clear the flag."""
    from sw2robot.editor.webserver import _default_mass_links
    from sw2robot.exporter.state import ComponentState
    comps = [
        ComponentState(name="SwOver", link_name="swover", world=_eye(),
                       density=1000.0, sw_mass_overridden=True),
        ComponentState(name="DensOvr", link_name="densovr", world=_eye(),
                       density=1000.0),
        ComponentState(name="MassOvr", link_name="massovr", world=_eye()),
        ComponentState(name="Ack", link_name="ack", world=_eye()),
        ComponentState(name="Still", link_name="still", world=_eye()),
    ]
    cfg = {
        "densities": {"densovr": 500.0},
        "masses": {"massovr": 0.3},
        "mass_reviewed": ["ack"],
    }
    pkg = _write_pkg(tmp_path, comps, cfg)
    flagged = _default_mass_links(str(pkg), "urdf/demo.urdf")
    assert flagged == {"still"}      # only the untouched, material-less link


def test_default_mass_links_judges_subassembly_links_by_their_parts(tmp_path):
    """A collapsed sub-assembly link has no material of its own; its SolidWorks
    mass is the sum of its parts', so only a material-less part inside flags it."""
    from sw2robot.editor.webserver import _default_mass_links
    from sw2robot.exporter.state import ComponentState, GraphState, SubGraph

    def part(name, **kw):
        return ComponentState(name=name, link_name=name.lower(), world=_eye(), **kw)

    def sub(name, path, **kw):
        return ComponentState(name=name, link_name=name.lower(), world=_eye(),
                              part_path=path, is_subassembly=True, sw_mass=1.0, **kw)

    subs = {
        "good.SLDASM": SubGraph(components=[part("A", material="ABS", density=1040.0),
                                            part("B", material="S45C", density=7850.0)]),
        "bad.SLDASM": SubGraph(components=[part("C", material="ABS", density=1040.0),
                                           part("D")]),
        "outer.SLDASM": SubGraph(components=[part("E", material="ABS", density=1040.0),
                                             sub("Inner", "innerbad.SLDASM")]),
        "innerbad.SLDASM": SubGraph(components=[part("F", density=1000.0)]),
        "mirrored.SLDASM": SubGraph(components=[part("G", mass_inherited_from="g.SLDPRT")]),
        # a nested sub-assembly whose internals were not extracted, even though
        # it carries a material value itself
        "opaque.SLDASM": SubGraph(components=[part("H", material="ABS", density=1040.0),
                                              sub("Hidden", "notextracted.SLDASM",
                                                  material="ABS", density=1040.0)]),
        # a (malformed) cycle must terminate, and cannot clear the flag
        "loop.SLDASM": SubGraph(components=[part("I", material="ABS", density=1040.0),
                                            sub("Again", "loop.SLDASM")]),
    }
    comps = [sub("Good", "good.SLDASM"), sub("Bad", "bad.SLDASM"),
             sub("Outer", "outer.SLDASM"), sub("Mirrored", "mirrored.SLDASM"),
             sub("Opaque", "opaque.SLDASM"), sub("Loop", "loop.SLDASM"),
             # internals not extracted: nothing to judge by, stays flagged
             sub("Unknown", "unknown.SLDASM")]
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    GraphState(robot_name="demo", source_assembly="x.SLDASM", components=comps,
               subassemblies=subs).save(str(pkg / "graph.json"))
    flagged = _default_mass_links(str(pkg), "urdf/demo.urdf")
    assert flagged == {"bad", "outer", "opaque", "loop", "unknown"}


def test_default_mass_links_empty_without_graph(tmp_path):
    from sw2robot.editor.webserver import _default_mass_links
    assert _default_mass_links(str(tmp_path), "urdf/demo.urdf") == set()
    assert _default_mass_links(None, None) == set()


def test_default_mass_links_judges_expanded_subassembly_parts_as_links(tmp_path):
    """A sub-assembly the build expanded is no URDF link: its own name is not
    flagged; its parts are, by their link names, and each part's own
    ``mass_reviewed`` / ``masses`` / ``densities`` entry clears it."""
    from sw2robot.editor.webserver import _default_mass_links
    from sw2robot.exporter.instance_tree import InstanceTree
    from sw2robot.exporter.state import ComponentState, GraphState, SubGraph

    def part(name, **kw):
        return ComponentState(name=name, link_name=name, world=_eye(), **kw)

    subs = {"arm.SLDASM": SubGraph(components=[
        part("plate", material="ABS", density=1040.0),
        part("screw", density=1000.0), part("pin"), part("nut")])}
    comps = [part("base", material="ABS", density=1040.0),
             ComponentState(name="arm", link_name="arm", world=_eye(),
                            part_path="arm.SLDASM", is_subassembly=True)]
    gs = GraphState(robot_name="demo", source_assembly="x.SLDASM",
                    components=comps, subassemblies=subs)
    names = {n.name: n.link_name for n in InstanceTree(gs)}
    links = [names[n] for n in ("base", "plate", "screw", "pin", "nut")]
    inertial = ('<inertial><mass value="0.1"/><inertia ixx="1" ixy="0" '
                'ixz="0" iyy="1" iyz="0" izz="1"/></inertial>')
    # the build expands the arm, as the URDF below has it
    pkg = _write_pkg(tmp_path, comps,
                     {"expand": ["arm"],
                      "mass_reviewed": [names["pin"]],
                      "masses": {names["nut"]: 0.2}})
    gs.save(str(pkg / "graph.json"))
    (pkg / "urdf").mkdir()
    (pkg / "urdf" / "demo.urdf").write_text(
        '<robot name="demo">' + "".join(
            f'<link name="{n}">{inertial}</link>' for n in links) + '</robot>')
    flagged = _default_mass_links(str(pkg), "urdf/demo.urdf")
    assert flagged == {names["screw"]}


def _expanded_arm_pkg(tmp_path, config):
    """A ``base`` and an ``arm`` sub-assembly the build expands: an upper and
    a fore part, neither with a material, on an elbow hinge (issue #684).

    Parameters
    ----------
    tmp_path : pathlib.Path
    config : str
        The joint config's text.

    Returns
    -------
    pathlib.Path
        The built package.
    """
    from test_classify_geo import O, Z, coinc_planes, conc, dup
    from test_expand import _comp, _edge

    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import GraphState, SubGraph

    upper = _comp("upper-1", "upper_1")
    fore = _comp("fore-1", "fore_1", xyz=(0, 0, 0.02))
    arm = SubGraph(components=[upper, fore], ground=["upper-1"], edges=[
        _edge("upper-1", "fore-1",
              dup(conc(O, Z), coinc_planes([0, 0, 0.02], Z)))])
    base = _comp("base-1", "base_1")
    base.material, base.density = "ABS", 1040.0
    inst = _comp("arm-1", "arm_1", xyz=(0.1, 0, 0), sub=True, path="arm.SLDASM")
    mount = _edge("base-1", "arm-1",
                  dup(conc([0.11, 0, 0], Z), conc([0.09, 0, 0], Z),
                      coinc_planes([0.1, 0, 0], Z)))
    for g in mount.mates:
        g.owners = ["base-1", "arm-1/upper-1"]
    for c in (upper, fore, base, inst):
        c.sw_mass = 0.1
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    GraphState(robot_name="demo", source_assembly="demo.SLDASM",
               components=[base, inst], edges=[mount], ground=["base-1"],
               subassemblies={"arm.SLDASM": arm}).save(str(pkg / "graph.json"))
    yml = pkg / "demo.joints.yaml"
    yml.write_text("base: base-1\n" + config, encoding="utf-8")
    build(str(pkg), config_path=str(yml), check_geometry=False)
    return pkg


@pytest.mark.parametrize("renamed", [
    {}, {"arm_1__fore_1": "forearm"},
    {"arm_1__upper_1": "upper_arm", "arm_1__fore_1": "forearm"}])
def test_default_mass_links_of_renamed_expanded_parts(tmp_path, renamed):
    """Issue #684: parts of an expanded sub-assembly renamed under
    ``link_names:`` are still judged as links, by their keys, however many
    of them are renamed; acknowledging them by their new names clears them."""
    from sw2robot.editor.webserver import _default_mass_links, _default_mass_names

    config = yaml.safe_dump({"link_names": renamed}) if renamed else ""
    pkg = _expanded_arm_pkg(tmp_path, config)
    for name in renamed.values():
        assert f'name="{name}"' in (pkg / "urdf" / "demo.urdf").read_text()
    assert (_default_mass_links(str(pkg), "urdf/demo.urdf")
            == {"arm_1__upper_1", "arm_1__fore_1"})
    # and are listed under the names the URDF gives them
    assert (_default_mass_names(str(pkg), "urdf/demo.urdf",
                                {"arm_1__upper_1", "arm_1__fore_1"})
            == sorted(renamed.get(k, k)
                      for k in ("arm_1__upper_1", "arm_1__fore_1")))

    reviewed = [renamed.get(k, k) for k in ("arm_1__upper_1", "arm_1__fore_1")]
    (pkg / "demo.joints.yaml").write_text(
        "base: base-1\n" + config + yaml.safe_dump({"mass_reviewed": reviewed}),
        encoding="utf-8")
    assert _default_mass_links(str(pkg), "urdf/demo.urdf") == set()


def test_default_mass_links_after_rename_panel(tmp_path):
    """Issue #684, the editor's rename (``/api/rename``) of both parts: the
    renamed rows carry the warning, and the export gate lets the export start
    once they are acknowledged."""
    import json
    import socket
    import threading
    import urllib.request

    from sw2robot.editor import webserver

    pkg = _expanded_arm_pkg(tmp_path, "")
    handler = webserver._Handler
    old = (handler.pkg_dir, handler.urdf_rel, handler.robot_name,
           handler.root_dir, handler.default_variant)
    handler.pkg_dir, handler.urdf_rel = str(pkg), "urdf/demo.urdf"
    handler.robot_name, handler.root_dir = "demo", str(pkg)
    handler.default_variant = None
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    httpd, port = webserver._bind_free_port(handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def _call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        with urllib.request.urlopen(urllib.request.Request(
                base + path, data=data,
                method="GET" if body is None else "POST")) as r:
            return json.loads(r.read())

    try:
        # the flagged links leave the server under the names of their rows:
        # a renamed one by its new name, one not renamed by its own
        assert _call("/api/rename", {"kind": "link", "old": "arm_1__upper_1",
                                     "new": "upper_arm"})["ok"]
        payload, code = webserver._export_gate(handler, {})
        assert code == 409
        assert payload["default_mass_links"] == ["arm_1__fore_1", "upper_arm"]
        assert _call("/api/components")["default_mass_links"] \
            == ["arm_1__fore_1", "upper_arm"]
        assert _call("/api/rename", {"kind": "link", "old": "arm_1__fore_1",
                                     "new": "forearm"})["ok"]
        comps = _call("/api/components")
        assert {n for n, row in comps["links"].items()
                if row["default_mass"]} == {"upper_arm", "forearm"}
        assert set(comps["default_mass_links"]) == {"upper_arm", "forearm"}
        assert set(comps["default_mass_links"]) <= set(comps["links"])
        flagged = webserver._default_mass_links(str(pkg), "urdf/demo.urdf")
        assert flagged == {"arm_1__upper_1", "arm_1__fore_1"}
        payload, code = webserver._export_gate(handler, {})
        assert code == 409
        assert set(payload["default_mass_links"]) == {"upper_arm", "forearm"}

        # "acknowledge all" sends the list back as it came; undone again so
        # the acknowledgement below starts from none
        assert _call("/api/set_mass_reviewed",
                     {"links": comps["default_mass_links"], "reviewed": True})
        assert _call("/api/components")["default_mass_links"] == []
        assert webserver._export_gate(handler, {}) is None
        assert _call("/api/set_mass_reviewed",
                     {"links": comps["default_mass_links"], "reviewed": False})
        assert webserver._export_gate(handler, {})[1] == 409

        yml = pkg / "demo.joints.yaml"
        yml.write_text(yml.read_text(encoding="utf-8")
                       + "mass_reviewed: [upper_arm, forearm]\n",
                       encoding="utf-8")
        assert webserver._default_mass_links(str(pkg), "urdf/demo.urdf") == set()
        assert webserver._export_gate(handler, {}) is None
    finally:
        httpd.shutdown()
        httpd.server_close()
        (handler.pkg_dir, handler.urdf_rel, handler.robot_name,
         handler.root_dir, handler.default_variant) = old
