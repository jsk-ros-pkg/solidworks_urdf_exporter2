"""Every per-link section and per-link reference of the joint config names a
link through one rule, :class:`sw2robot.exporter.linkref.LinkIndex`.

A small synthetic robot is renamed so that one URDF name needs sanitising
(``left thigh`` -> ``left_thigh``) and one clashes with another link's key
(``thigh_2`` renamed to ``foot_1`` pushes link ``foot_1`` to ``foot_1_2``).
Two wheels share one mesh, so the mesh's name names neither.
"""

import numpy as np
import pytest

from sw2robot.exporter.model import Component, build_model, to_graph_state

LINK_NAMES = {"thigh_1": "left thigh", "thigh_2": "foot_1"}
# reference -> the key it must reach (None: no link, with a warning)
REFS = {
    "base_link": "body",            # the root's URDF name
    "body": "body",                 # the key
    "Thigh-1": "thigh_1",           # the SolidWorks name
    "left_thigh": "thigh_1",        # a rename, sanitised
    "foot_1_2": "foot_1",           # the de-duplicated URDF name
    "foot_1": "foot_1",             # a key wins over another link's URDF name
    "thigh_2": "thigh_2",
}
SHARED_MESH = "wheel"


def _component(name, link_name, *, fixed=False, mesh_file=None):
    return Component(
        name=name, link_name=link_name, part_path=None, is_subassembly=False,
        world=np.eye(4), fixed=fixed, dof=0, mesh_file=mesh_file,
        sw_mass=1.0, sw_com=[0, 0, 0], sw_inertia=[1, 0, 0, 1, 0, 1],
    )


def _graph():
    comps = [
        _component("Body-1", "body", fixed=True),
        _component("Thigh-1", "thigh_1"),
        _component("Thigh-2", "thigh_2"),
        _component("Foot-1", "foot_1"),
        _component("Wheel-1", "wheel_1", mesh_file="meshes/wheel.stl"),
        _component("Wheel-2", "wheel_2", mesh_file="meshes/wheel.stl"),
    ]
    return to_graph_state(comps, {}, ["Body-1"], "demo", "demo.SLDASM")


def _config(**extra):
    rows = [("body", "thigh_1"), ("body", "thigh_2"), ("thigh_2", "foot_1"),
            ("body", "wheel_1"), ("body", "wheel_2")]
    cfg = {"base": "body",
           "joints": [{"parent": p, "child": c, "type": "fixed"}
                      for p, c in rows],
           "link_names": dict(LINK_NAMES)}
    cfg.update(extra)
    return cfg


def _build(capsys, **extra):
    model = build_model(_graph(), config=_config(**extra))
    return model, capsys.readouterr().out


def test_urdf_names_are_the_ones_the_refs_use():
    from sw2robot.exporter.urdf_writer import emitted_link_names

    model = build_model(_graph(), config=_config())
    names = emitted_link_names(model, LINK_NAMES)
    assert {k: names[k] for k in ("body", "thigh_1", "thigh_2", "foot_1")} \
        == {"body": "base_link", "thigh_1": "left_thigh",
            "thigh_2": "foot_1", "foot_1": "foot_1_2"}


SECTIONS = {
    "masses": (lambda ref: {ref: 2.5},
               lambda c: c.mass_target == 2.5),
    "densities": (lambda ref: {ref: 1234.0},
                  lambda c: c.density_override and c.density == 1234.0),
    "frame_only": (lambda ref: [ref], lambda c: c.frame_only),
    "collision": (lambda ref: {ref: {"mode": "none"}},
                  lambda c: c.collision is not None),
}


@pytest.mark.parametrize("section", sorted(SECTIONS))
@pytest.mark.parametrize("ref", sorted(REFS))
def test_value_section_reaches_the_named_link_only(capsys, section, ref):
    value, is_set = SECTIONS[section]
    model, _out = _build(capsys, **{section: value(ref)})
    assert [c.link_name for c in model.components if is_set(c)] == [REFS[ref]]


def test_mass_only_reaches_a_renamed_link(capsys):
    model, _out = _build(capsys, mass_only=["left_thigh", "foot_1_2"])
    assert sorted(c.link_name for c in model.components if c.mass_only) \
        == ["foot_1", "thigh_1"]


@pytest.mark.parametrize("section", sorted(SECTIONS))
def test_shared_mesh_warns_and_applies_to_none(capsys, section):
    value, is_set = SECTIONS[section]
    model, out = _build(capsys, **{section: value(SHARED_MESH)})
    assert [c.link_name for c in model.components if is_set(c)] == []
    assert f"WARN: {section}: '{SHARED_MESH}' is the mesh of 2 links" in out
    assert "applied to none" in out


def test_urdf_name_key_says_which_key_to_use(capsys):
    _model, out = _build(capsys, masses={"left_thigh": 1.0})
    assert "'left_thigh' is the URDF name of link 'thigh_1'; use 'thigh_1'" \
        in out


@pytest.mark.parametrize("ref", sorted(REFS))
def test_port_parent_resolves_like_a_key(capsys, ref):
    model, _out = _build(capsys, ports=[{"parent": ref, "name": "tip"}])
    assert [(p.name, p.parent_link) for p in model.ports] \
        == [("tip", REFS[ref])]


def test_port_parent_on_a_shared_mesh_stops_the_build(capsys):
    from sw2robot.exporter.jointcfg import ConfigError
    with pytest.raises(ConfigError) as e:
        _build(capsys, ports=[{"parent": SHARED_MESH}])
    assert f"'{SHARED_MESH}' is the mesh of 2 links" in str(e.value)


def test_substring_port_parent_still_works_with_a_warning(capsys):
    model, out = _build(capsys, ports=[{"parent": "oot"}])
    assert [p.parent_link for p in model.ports] == ["foot_1"]
    assert "port parent 'oot' names no link" in out
    assert "write 'foot_1'" in out


def test_unknown_port_parent_stops_the_build(capsys):
    from sw2robot.exporter.jointcfg import ConfigError
    with pytest.raises(ConfigError,
                       match="ports: parent 'nothing_like_it': names no link"):
        _build(capsys, ports=[{"parent": "nothing_like_it"}])


@pytest.mark.parametrize("ref", ["left_thigh", "Thigh-1", "thigh_1"])
def test_mirror_root_resolves_like_a_key(capsys, ref):
    model, _out = _build(
        capsys, mirror_limbs=[{"root": ref, "plane": "xz", "prefix": "m_"}],
        masses={"m_thigh_1": 3.0})
    generated = [c for c in model.components
                 if getattr(c, "mirrored_from", None)]
    assert [(c.link_name, c.mirrored_from) for c in generated] \
        == [("m_thigh_1", "thigh_1")]
    # the second pass of the per-link overrides reaches the generated link
    assert generated[0].mass_target == 3.0


def test_mirror_root_on_a_shared_mesh_is_not_generated(capsys):
    from sw2robot.exporter.limb_mirror import mirror_limbs

    model = build_model(_graph(), config=_config())
    before = len(model.components)
    reports = mirror_limbs(model, [{"root": SHARED_MESH, "prefix": "m_"}],
                           link_overrides=LINK_NAMES)
    assert len(model.components) == before
    assert "is the mesh of 2 links" in reports[0]["skip"]


def test_mirror_attach_to_resolves_like_a_key(capsys):
    model, _out = _build(capsys, mirror_limbs=[
        {"root": "thigh_1", "plane": "xz", "prefix": "m_",
         "attach_to": "foot_1_2"}])
    joint = next(j for j in model.joints if j.child == "m_thigh_1")
    assert joint.parent == "foot_1"


@pytest.mark.parametrize(("ref", "link"), [
    ("base_link", "base_link"),
    ("body", "base_link"),
    ("thigh_1", "left_thigh"),
    ("Thigh-1", "left_thigh"),
    ("foot_1_2", "foot_1_2"),
    # a URDF name is what gazebo_sensors documents, so it wins here
    ("foot_1", "foot_1"),
])
def test_sensor_link_accepts_a_key_or_a_urdf_name(ref, link):
    from sw2robot.exporter.ros_export import place_sensor_frames

    model = build_model(_graph(), config=_config())
    out = place_sensor_frames(
        model, [{"name": "probe", "type": "contact", "link": ref}],
        LINK_NAMES)
    assert [e["link"] for e in out] == [link]


def test_sensor_link_on_a_shared_mesh_warns(capsys):
    from sw2robot.exporter.ros_export import place_sensor_frames

    model = build_model(_graph(), config=_config())
    capsys.readouterr()
    out = place_sensor_frames(
        model, [{"name": "probe", "type": "contact", "link": SHARED_MESH}],
        LINK_NAMES)
    assert [e["link"] for e in out] == [SHARED_MESH]
    assert "WARN: gazebo_sensors: 'probe': 'wheel' is the mesh of 2 links" \
        in capsys.readouterr().out


# ------------------------------------------------------------------ editor

@pytest.fixture
def pkg(tmp_path):
    """A built package of the synthetic robot, its config keyed every way
    the editor has to read: flow style, quoted keys, URDF names."""
    import trimesh
    import yaml

    from sw2robot.exporter.export import build

    (tmp_path / "meshes").mkdir()
    trimesh.creation.box().export(str(tmp_path / "meshes" / "wheel.stl"))
    _graph().save(str(tmp_path / "graph.json"))
    cfg = yaml.safe_dump(_config(), sort_keys=False)
    cfg += ("masses: {'left_thigh': 2.5, \"foot_1_2\": 4.0}\n"
            "densities: {base_link: 1234}\n"
            "mass_reviewed: ['thigh_2']\n"
            "collision:\n  Thigh-2: {mode: none}\n")
    config = tmp_path / "demo.joints.yaml"
    config.write_text(cfg, encoding="utf-8")
    build(str(tmp_path), config_path=str(config), check_geometry=False)
    assert (tmp_path / "urdf" / "demo.urdf").is_file()
    return tmp_path


def test_default_mass_links_reads_keys_through_the_index(pkg):
    from sw2robot.editor.webserver import _default_mass_links

    flagged = _default_mass_links(str(pkg), "urdf/demo.urdf")
    # masses / densities / mass_reviewed settle these, whatever name they use
    assert not flagged & {"thigh_1", "foot_1", "body", "thigh_2"}
    assert {"wheel_1", "wheel_2"} <= flagged


def test_collision_panel_lists_an_entry_under_its_links_urdf_name(pkg):
    from sw2robot.editor.webserver import _collision_payload

    txt = (pkg / "demo.joints.yaml").read_text(encoding="utf-8")
    links = _collision_payload(txt, str(pkg), "urdf/demo.urdf")["links"]
    # thigh_2 is emitted as foot_1; foot_1 itself as foot_1_2
    assert {name: e["key"] for name, e in links.items()} == {"foot_1": "Thigh-2"}


def test_components_api_resolves_flow_style_and_urdf_name_keys(pkg):
    import json
    import socket
    import threading
    import urllib.request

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
        with urllib.request.urlopen(f"{base}/api/components") as r:
            links = json.loads(r.read())["links"]
    finally:
        httpd.shutdown()
        httpd.server_close()
    got = {name: (row["mass"], row["override"], row["reviewed"])
           for name, row in links.items()
           if row["mass"] or row["override"] or row["reviewed"]}
    assert got == {"left_thigh": (2.5, None, False),
                   "foot_1_2": (4.0, None, False),
                   "base_link": (None, 1234.0, False),
                   "foot_1": (None, None, True)}


@pytest.mark.parametrize("frame_only", [False, True])
def test_contact_sensor_on_a_link_without_collision_stops_the_build(
        tmp_path, frame_only):
    """A contact sensor reports its link's collisions.  On a link left with
    none (here ``frame_only:``) the build wrote it anyway, and only the ROS 2
    export refused it later -- a variant build refuses it at once."""
    import trimesh
    import yaml

    from sw2robot.exporter.export import build

    (tmp_path / "meshes").mkdir()
    trimesh.creation.box().export(str(tmp_path / "meshes" / "wheel.stl"))
    _graph().save(str(tmp_path / "graph.json"))
    cfg = _config(gazebo_sensors=[{"name": "bump", "type": "contact",
                                   "link": "wheel_1"}])
    if frame_only:
        cfg["frame_only"] = ["wheel_1"]
    config = tmp_path / "demo.joints.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    if not frame_only:
        build(str(tmp_path), config_path=str(config), check_geometry=False)
        return
    with pytest.raises(ValueError, match="'bump' is on link 'wheel_1', "
                                         "which has no collision"):
        build(str(tmp_path), config_path=str(config), check_geometry=False)
