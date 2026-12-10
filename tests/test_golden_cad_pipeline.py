"""Golden (characterization) tests that PIN the current CAD->URDF edit output.

These do not assert that the output is *correct* -- they assert it does not
*change*.  They exist as the safety net for the planned refactor that unifies
the two parallel edit systems (the joints.yaml + ``build()`` rebuild used by the
web server, and the ``JointEdit`` overlay + ``build_urdf`` used by core.py) onto
a single overlay applied directly to the URDF.  Every edit that will migrate is
locked here against the committed ``tests/golden`` snapshots, so the refactor is
verified by "the bytes are identical".

Coverage (all on the committed ``examples/fingertip`` package, headless -- no
SolidWorks):
  * base build                      -> fingertip_base.urdf
  * config build (rename/type/      -> fingertip_edited.urdf
    limits/mimic)
  * axis flip saved in joints.yaml  -> fingertip_flip.urdf
  * rename saved in joints.yaml     -> fingertip_rename_direct.urdf
  * colors: round-trip through joints.yaml -> _read_colors

To intentionally re-baseline after a deliberate output change, run with
``SW2ROBOT_UPDATE_GOLDEN=1`` and review the diff before committing.
"""

import os
import re
import shutil
import sys
from pathlib import Path

import pytest

# These are byte-for-byte snapshots baselined on Linux.  After the <inertial>
# block (normalised below), the remaining URDF still carries mesh-derived
# coordinates whose full-precision float formatting differs slightly across
# platforms (numpy/BLAS), so the snapshots only match on Linux.  Their job is
# drift detection against that baseline -- not cross-platform correctness, which
# the inertia/geometry maths covers in test_autoinit / test_sw_inertia -- so run
# them on Linux only.
pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="golden URDF snapshots are baselined on Linux "
           "(mesh-coordinate float formatting differs across platforms)")

# mass / CoM / inertia are recomputed by build() from the mesh (trimesh) -- they
# are NOT what the edit-overlay refactor touches, and their exact values vary
# with platform / optional-dep availability (scipy, the 3dxml loader).  Collapse
# the <inertial> block so the golden stays stable and focuses on the edit-driven
# structure (names / types / limits / axis / mimic).  The inertia maths has its
# own tests (test_autoinit, test_sw_inertia).
_INERTIAL = re.compile(r"<inertial>.*?</inertial>", re.DOTALL)


def _normalize(urdf_text):
    return _INERTIAL.sub("<inertial/>", urdf_text)

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN = REPO_ROOT / "tests" / "golden"
FINGERTIP = REPO_ROOT / "examples" / "fingertip"
URDF_REL = "urdf/fingertip.urdf"

# joint / link names in the committed fingertip fixture
REV_JOINT = "fingertip_front_2__fingertip_back_1"
TIP_LINK = "fingertip_back_1"


def _require_fixture():
    if not (FINGERTIP / "graph.json").is_file():
        pytest.skip(f"missing fixture graph: {FINGERTIP / 'graph.json'}")


def _fresh_pkg(tmp_path):
    """A throwaway copy of the fingertip package (graph.json + meshes) so a build
    never dirties the committed fixture."""
    work = tmp_path / "pkg"
    (work / "meshes").mkdir(parents=True)
    shutil.copy2(FINGERTIP / "graph.json", work / "graph.json")
    for f in (FINGERTIP / "meshes").iterdir():
        if f.is_file():
            shutil.copy2(f, work / "meshes" / f.name)
    return work


def _assert_golden(name, actual):
    """Compare ``actual`` (with its <inertial> blocks normalized away) to
    ``tests/golden/<name>`` line for line, or re-baseline under
    SW2ROBOT_UPDATE_GOLDEN."""
    actual = _normalize(actual)
    golden = GOLDEN / name
    if os.environ.get("SW2ROBOT_UPDATE_GOLDEN"):
        golden.write_text(actual, encoding="utf-8")
        pytest.skip(f"re-baselined {name}")
    assert golden.is_file(), f"missing golden {golden} (run SW2ROBOT_UPDATE_GOLDEN=1)"
    expected = golden.read_text(encoding="utf-8")
    assert actual.splitlines() == expected.splitlines(), (
        f"{name} drifted from the committed golden -- the edit pipeline changed "
        f"its URDF output.  If intentional, re-baseline with "
        f"SW2ROBOT_UPDATE_GOLDEN=1 and review the diff."
    )


def test_golden_base_build(tmp_path):
    """build() with no config -> the baseline URDF."""
    _require_fixture()
    from sw2robot.exporter.export import build

    work = _fresh_pkg(tmp_path)
    urdf = build(str(work))
    _assert_golden("fingertip_base.urdf", Path(urdf).read_text(encoding="utf-8"))


def test_golden_edited_build(tmp_path):
    """build() with the edit config -> rename + type override + limits + mimic
    all baked into the URDF (the edits that migrate to the overlay)."""
    _require_fixture()
    from sw2robot.exporter.export import build

    work = _fresh_pkg(tmp_path)
    cfg = GOLDEN / "fingertip_edit.joints.yaml"
    urdf = build(str(work), config_path=str(cfg))
    _assert_golden("fingertip_edited.urdf", Path(urdf).read_text(encoding="utf-8"))


def _edit_yaml_and_rebuild(work, edit):
    """Build ``work``, change its joints.yaml with ``edit(doc, urdf_text)``
    as the editor does, and rebuild; return the rebuilt URDF text."""
    from sw2robot.editor.webserver import _parse_doc
    from sw2robot.exporter.export import build

    build(str(work))
    yml = work / "fingertip.joints.yaml"
    doc = _parse_doc(yml.read_text(encoding="utf-8"))
    edit(doc, (work / URDF_REL).read_text(encoding="utf-8"))
    yml.write_text(doc.text, encoding="utf-8")
    build(str(work), config_path=str(yml))
    return (work / URDF_REL).read_text(encoding="utf-8")


def test_golden_flip_axis(tmp_path):
    """A flip recorded in joints.yaml (the editor's /api/set_axis) reverses
    the revolute joint in the rebuilt URDF."""
    _require_fixture()
    from sw2robot.editor.webserver import _flip_in_package_yaml

    work = _fresh_pkg(tmp_path)
    urdf = _edit_yaml_and_rebuild(
        work, lambda doc, utxt: _flip_in_package_yaml(doc, utxt, REV_JOINT,
                                                      str(work)))
    _assert_golden("fingertip_flip.urdf", urdf)


def test_golden_rename(tmp_path):
    """A link and a joint renamed in joints.yaml (the editor's /api/rename)
    carry the new names, and every reference to them, in the rebuilt URDF."""
    _require_fixture()

    def rename(doc, _utxt):
        doc.set_map_entry("link_names", TIP_LINK, "tip", at="start")
        doc.set_map_entry("joint_names", REV_JOINT, "bend", at="start")

    work = _fresh_pkg(tmp_path)
    _assert_golden("fingertip_rename_direct.urdf",
                   _edit_yaml_and_rebuild(work, rename))


def test_color_config_round_trips(tmp_path):
    """A per-link colour stored in the package's <name>.joints.yaml `colors:`
    block is read back verbatim by _read_colors (the colour storage/read contract
    the refactor must preserve)."""
    _require_fixture()
    from sw2robot.editor.webserver import _read_colors
    from sw2robot.exporter.export import build

    work = _fresh_pkg(tmp_path)
    # the web server keys the config off the URDF stem; mirror that layout so
    # _read_colors (which reads <stem>.joints.yaml) finds the colours block
    shutil.copy2(GOLDEN / "fingertip_edit.joints.yaml", work / "fingertip.joints.yaml")
    build(str(work), config_path=str(work / "fingertip.joints.yaml"))
    assert _read_colors(str(work), URDF_REL) == {TIP_LINK: "#ff0000"}
