"""What a ``mirror_limbs:`` copy WITHOUT a row of its own gets from its
source's rows, measured in the built URDF.

What reaches a copy is what holds on its source (the order within one link
included), not each source row by itself: a ``masses:`` entry that loses to
``inertial:`` on the source, or a ``mass_only:`` the build ignores on a
moving source, does not reach the copy either.  The expected values are
those the build gave before :mod:`sw2robot.exporter.link_settings` decided
it, for every combination of source rows, on a moving link (``arm``, on a
hinge) and on a fixed one (``plate``, welded to the arm) -- except where
the source's ``inertial:`` entry holds: that entry reaches the copy now,
reflected through the xz plane (``ixy`` and ``iyz`` change sign).
"""
import contextlib
import io
import itertools
import os
import xml.etree.ElementTree as ET

import pytest
import trimesh
from test_loop_mimic import _comp, _graph, _hinge_z

from sw2robot.exporter import link_settings as ls
from sw2robot.exporter import sectioncfg

SECTIONS = ("masses", "densities", "inertial", "mass_only", "frame_only")
INERTIAL = {"mass": 0.3, "com": [0.01, 0.02, 0.0], "ixx": 1e-4, "ixy": 1e-6,
            "ixz": 2e-6, "iyy": 1e-4, "iyz": 3e-6, "izz": 1e-4}


def _row(section, link):
    return {"masses": {link: 0.5}, "densities": {link: 7850},
            "inertial": {link: INERTIAL}, "mass_only": [link],
            "frame_only": [link]}[section]


def _part(name, xyz, fixed=False):
    comp = _comp(name, xyz, fixed=fixed)
    comp.mesh_file = f"meshes/{name}.stl"
    comp.material, comp.density = "Aluminium", 2700.0
    comp.sw_mass, comp.sw_com = 0.2, [0.01, 0.02, 0.03]
    comp.sw_inertia = [2e-4, 1e-5, 2e-5, 3e-4, 3e-5, 4e-4]
    return comp


def _build(tmp_path, rows):
    """The URDF of a 'base' with an 'arm' on a hinge and a 'plate' fixed
    to the arm, the arm limb mirrored as ``right_arm`` / ``right_plate``."""
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.urdf_writer import render_urdf

    graph = _graph([_part("base", (0, 0, 0), fixed=True),
                    _part("arm", (0, 0.5, 0)), _part("plate", (0, 0.7, 0))],
                   [_hinge_z("base", "arm", (0, 0.5, 0)),
                    _hinge_z("arm", "plate", (0, 0.7, 0))], ["base"])
    cfg = {"base": "base",
           "joints": [{"parent": "base", "child": "arm", "type": "revolute",
                       "lower": -1.0, "upper": 1.0},
                      {"parent": "arm", "child": "plate", "type": "fixed"}],
           "mirror_limbs": [{"root": "arm", "plane": "xz",
                             "prefix": "right_"}],
           **rows}
    meshes = tmp_path / "meshes"
    os.makedirs(meshes, exist_ok=True)
    for name in ("base", "arm", "plate"):
        trimesh.creation.box((0.1, 0.05, 0.02)).export(meshes / f"{name}.stl")
    urdf_path = str(tmp_path / "urdf" / "t.urdf")
    with contextlib.redirect_stdout(io.StringIO()) as log:
        model = build_model(graph, config=cfg, meshes_dir=str(meshes))
        urdf, _mass_only = render_urdf(model, urdf_path)
    return ET.fromstring(urdf), log.getvalue()


def _measure(root, link):
    """``(mass, (ixx, ixy, ixz, iyy, iyz, izz), number of visuals)`` of
    ``link`` as the URDF writes them (None for no <inertial>)."""
    el = root.find(f"link[@name='{link}']")
    mass = el.find("inertial/mass")
    inertia = el.find("inertial/inertia")
    return (None if mass is None else mass.get("value"),
            None if inertia is None else tuple(
                inertia.get(k) for k in ("ixx", "ixy", "ixz", "iyy", "iyz",
                                         "izz")),
            len(el.findall("visual")))


def _cases():
    for link in ("arm", "plate"):
        for n in range(len(SECTIONS) + 1):
            for subset in itertools.combinations(SECTIONS, n):
                yield link, subset


def _key(link, subset):
    return f"{link}:{'+'.join(subset) or '-'}"


# what the copy of each link got from each combination of source rows
# before link_settings, as the URDF writer wrote it; where `inertial:`
# holds on the source, its entry reflected (mass 0.3, ixy and iyz negated)
EXPECTED = {
    'arm:-': ('0.2', ('0.0002', '-1e-05', '2e-05', '0.0003', '-3e-05', '0.0004'), 1),
    'arm:masses': ('0.5', ('0.0005', '-2.5e-05', '5e-05', '0.00075', '-7.5e-05', '0.001'), 1),
    'arm:densities': ('0.581481', ('0.000581481', '-2.90741e-05', '5.81481e-05', '0.000872222', '-8.72222e-05', '0.00116296'), 1),
    'arm:inertial': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 1),
    'arm:mass_only': ('0.2', ('0.0002', '-1e-05', '2e-05', '0.0003', '-3e-05', '0.0004'), 1),
    'arm:frame_only': (None, None, 0),
    'arm:masses+densities': ('0.5', ('0.0005', '-2.5e-05', '5e-05', '0.00075', '-7.5e-05', '0.001'), 1),
    'arm:masses+inertial': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 1),
    'arm:masses+mass_only': ('0.5', ('0.0005', '-2.5e-05', '5e-05', '0.00075', '-7.5e-05', '0.001'), 1),
    'arm:masses+frame_only': (None, None, 0),
    'arm:densities+inertial': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 1),
    'arm:densities+mass_only': ('0.581481', ('0.000581481', '-2.90741e-05', '5.81481e-05', '0.000872222', '-8.72222e-05', '0.00116296'), 1),
    'arm:densities+frame_only': (None, None, 0),
    'arm:inertial+mass_only': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 1),
    'arm:inertial+frame_only': (None, None, 0),
    'arm:mass_only+frame_only': (None, None, 0),
    'arm:masses+densities+inertial': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 1),
    'arm:masses+densities+mass_only': ('0.5', ('0.0005', '-2.5e-05', '5e-05', '0.00075', '-7.5e-05', '0.001'), 1),
    'arm:masses+densities+frame_only': (None, None, 0),
    'arm:masses+inertial+mass_only': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 1),
    'arm:masses+inertial+frame_only': (None, None, 0),
    'arm:masses+mass_only+frame_only': (None, None, 0),
    'arm:densities+inertial+mass_only': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 1),
    'arm:densities+inertial+frame_only': (None, None, 0),
    'arm:densities+mass_only+frame_only': (None, None, 0),
    'arm:inertial+mass_only+frame_only': (None, None, 0),
    'arm:masses+densities+inertial+mass_only': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 1),
    'arm:masses+densities+inertial+frame_only': (None, None, 0),
    'arm:masses+densities+mass_only+frame_only': (None, None, 0),
    'arm:masses+inertial+mass_only+frame_only': (None, None, 0),
    'arm:densities+inertial+mass_only+frame_only': (None, None, 0),
    'arm:masses+densities+inertial+mass_only+frame_only': (None, None, 0),
    'plate:-': ('0.2', ('0.0002', '-1e-05', '2e-05', '0.0003', '-3e-05', '0.0004'), 1),
    'plate:masses': ('0.5', ('0.0005', '-2.5e-05', '5e-05', '0.00075', '-7.5e-05', '0.001'), 1),
    'plate:densities': ('0.581481', ('0.000581481', '-2.90741e-05', '5.81481e-05', '0.000872222', '-8.72222e-05', '0.00116296'), 1),
    'plate:inertial': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 1),
    'plate:mass_only': ('0.2', ('0.0002', '-1e-05', '2e-05', '0.0003', '-3e-05', '0.0004'), 0),
    'plate:frame_only': (None, None, 0),
    'plate:masses+densities': ('0.5', ('0.0005', '-2.5e-05', '5e-05', '0.00075', '-7.5e-05', '0.001'), 1),
    'plate:masses+inertial': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 1),
    'plate:masses+mass_only': ('0.5', ('0.0005', '-2.5e-05', '5e-05', '0.00075', '-7.5e-05', '0.001'), 0),
    'plate:masses+frame_only': (None, None, 0),
    'plate:densities+inertial': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 1),
    'plate:densities+mass_only': ('0.581481', ('0.000581481', '-2.90741e-05', '5.81481e-05', '0.000872222', '-8.72222e-05', '0.00116296'), 0),
    'plate:densities+frame_only': (None, None, 0),
    'plate:inertial+mass_only': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 0),
    'plate:inertial+frame_only': (None, None, 0),
    'plate:mass_only+frame_only': (None, None, 0),
    'plate:masses+densities+inertial': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 1),
    'plate:masses+densities+mass_only': ('0.5', ('0.0005', '-2.5e-05', '5e-05', '0.00075', '-7.5e-05', '0.001'), 0),
    'plate:masses+densities+frame_only': (None, None, 0),
    'plate:masses+inertial+mass_only': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 0),
    'plate:masses+inertial+frame_only': (None, None, 0),
    'plate:masses+mass_only+frame_only': (None, None, 0),
    'plate:densities+inertial+mass_only': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 0),
    'plate:densities+inertial+frame_only': (None, None, 0),
    'plate:densities+mass_only+frame_only': (None, None, 0),
    'plate:inertial+mass_only+frame_only': (None, None, 0),
    'plate:masses+densities+inertial+mass_only': ('0.3', ('0.0001', '-1e-06', '2e-06', '0.0001', '-3e-06', '0.0001'), 0),
    'plate:masses+densities+inertial+frame_only': (None, None, 0),
    'plate:masses+densities+mass_only+frame_only': (None, None, 0),
    'plate:masses+inertial+mass_only+frame_only': (None, None, 0),
    'plate:densities+inertial+mass_only+frame_only': (None, None, 0),
    'plate:masses+densities+inertial+mass_only+frame_only': (None, None, 0),
}


@pytest.mark.parametrize("link,subset", list(_cases()),
                         ids=[_key(*c) for c in _cases()])
def test_a_copy_without_rows_exports_as_before(tmp_path, link, subset):
    rows = {}
    for section in subset:
        rows[section] = _row(section, link)
    root, _log = _build(tmp_path, rows)
    assert _measure(root, f"right_{link}") == EXPECTED[_key(link, subset)]


def test_the_table_covers_every_source_section():
    # a new per-link section that reaches a copy needs a row in this table;
    # collision: is no weight setting, and what reaches a copy of it is
    # measured in test_mirror_copy_collision
    reaching = {s for s, carried in ls.FROM_SOURCE.items()
                if carried or s in ls.MASS_GROUP} - {ls.COLLISION}
    assert reaching <= set(SECTIONS), reaching - set(SECTIONS)
    assert set(SECTIONS) <= {*sectioncfg.LINK_MAPS, *sectioncfg.LINK_LISTS}


def test_an_ignored_source_row_is_not_reported_as_holding_on_the_copy():
    rows = {"masses": {"arm": 0.5}, "inertial": {"arm": INERTIAL},
            "mass_only": {"arm": True}, "densities": {"plate": 7850},
            "frame_only": {"plate": True}}
    moving = ls.moving_links(["base", "arm", "plate"],
                             {"arm": "revolute", "plate": "fixed"})
    assert moving == {"base", "arm"}
    get = ls.effective_link_settings
    # inertial: holds on arm and reaches its copy reflected; masses: lost
    # to it, mass_only: lost to the hinge, and neither reaches the copy
    assert get(rows, "arm", None, moving) == {
        "inertial": (INERTIAL, ls.OWN)}
    assert ls.ignored_link_rows(rows, "arm", None, moving) == {
        "masses": "inertial", "mass_only": ls.MOVES}
    assert set(get(rows, "right_arm", "arm", moving, (1, -1, 1))) == {
        "inertial"}
    # frame_only drops the whole mass group
    assert get(rows, "right_plate", "plate", moving, (1, -1, 1)) == {
        "frame_only": (True, ls.SOURCE)}
    assert ls.ignored_link_rows(rows, "plate", None, moving) == {
        "densities": "frame_only"}


def test_the_inertial_warning_comes_from_the_same_rule(tmp_path):
    _root, log = _build(tmp_path, {"masses": {"arm": 0.5},
                                   "inertial": {"arm": INERTIAL}})
    assert log.count("`inertial:` wins and the `masses:` entry (0.5) is "
                     "ignored") == 1
