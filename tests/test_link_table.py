"""The link table the build writes (which component became which link,
which row made which joint) and the editor's default-mass review that reads
it.

The assembly is ``rig`` of the generated name test: a ``base`` holding an
``arm``, a ``leg``, a ``plate``, a ``grip`` sub-assembly and a ``rack`` of
two ``tray`` sub-assemblies only; no part has a material.
"""
import json
import shutil

import yaml
from test_editor_name_invariants_generated import (
    ADDIN_LINKS,
    ROBOT,
    _build,
    _package,
)

from sw2robot.editor.server.joint_rows import _live_rows
from sw2robot.editor.server.package import (
    _default_mass_links,
    _link_table,
)
from sw2robot.exporter.link_table import table_path

URDF = f"urdf/{ROBOT}.urdf"


def test_an_excluded_part_is_not_reviewed(tmp_path):
    pkg = _package(tmp_path, {"exclude": "part"})
    flagged = _default_mass_links(str(pkg), URDF)
    assert "plate_1" not in flagged
    assert "arm_1" in flagged


def test_parts_of_a_subassembly_of_subassemblies_are_reviewed(tmp_path):
    pkg = _package(tmp_path, {"rack": "expand"})
    flagged = _default_mass_links(str(pkg), URDF)
    assert "rack_1" not in flagged
    assert {"rack_1__tray_1__shelf_1", "rack_1__tray_2__lid_1"} <= flagged
    table = _link_table(str(pkg), URDF)
    entry = table["links"]["rack_1__tray_1__lid_1"]
    assert entry["components"] == ["rack-1/tray-1/lid-1"]
    assert entry["expanded"]


def test_only_links_are_flagged(tmp_path):
    pkg = _package(tmp_path, {"exclude": "whole", "grip": "expand"})
    table = _link_table(str(pkg), URDF)
    keys = {e["key"] for e in table["links"].values()}
    flagged = _default_mass_links(str(pkg), URDF)
    assert flagged
    assert flagged <= keys


def test_addin_link_of_an_excluded_component_builds(tmp_path):
    # the first build wrote a row under the add-in's name 'plate_link';
    # excluding the plate leaves that row unused instead of refusing it
    pkg = _package(tmp_path, {"addin": "on", "exclude": "part"})
    table = _link_table(str(pkg), URDF)
    assert ADDIN_LINKS["plate-1"] not in table["links"]
    entry = table["links"][ADDIN_LINKS["arm-1"]]
    assert entry["addin"] and entry["components"] == ["arm-1"]


def test_a_package_without_a_table_rebuilds_it(tmp_path):
    pkg = _package(tmp_path, {"grip": "expand", "names": "part"})
    path = table_path(pkg / URDF)
    written = json.loads(open(path, encoding="utf-8").read())
    assert written["links"]["upper"]["renamed"]
    flagged = _default_mass_links(str(pkg), URDF)
    (pkg / "urdf" / f"{ROBOT}.links.json").unlink()
    rebuilt = _link_table(str(pkg), URDF)
    assert rebuilt["links"] == written["links"]
    assert rebuilt["joints"] == written["joints"]
    assert _default_mass_links(str(pkg), URDF) == flagged


def _flags_and_table(pkg):
    return (_default_mass_links(str(pkg), URDF),
            _link_table(str(pkg), URDF)["links"])


def test_a_table_left_from_another_urdf_is_rebuilt(tmp_path):
    # the URDF is built again (by a build that writes no table, or put back
    # from elsewhere) while the table of the first build stays beside it
    pkg = _package(tmp_path, {})
    path = table_path(pkg / URDF)
    stale = open(path, encoding="utf-8").read()
    yml = pkg / f"{ROBOT}.joints.yaml"
    yml.write_text(yml.read_text(encoding="utf-8")
                   + "link_names:\n  arm_1: upper\n", encoding="utf-8")
    _build(pkg)
    flagged, links = _flags_and_table(pkg)
    assert "upper" in links and "arm_1" not in links
    with open(path, "w", encoding="utf-8") as f:
        f.write(stale)
    assert _flags_and_table(pkg) == (flagged, links)
    with open(path, "w", encoding="utf-8") as f:
        f.write(stale[:len(stale) // 2])  # cut off while writing
    assert _flags_and_table(pkg) == (flagged, links)


def test_rows_without_a_built_urdf_are_those_the_build_reads(tmp_path):
    pkg = _package(tmp_path, {"grip": "no_expand"})
    txt = (pkg / f"{ROBOT}.joints.yaml").read_text(encoding="utf-8")
    built = _live_rows(str(pkg), txt)
    assert built and built != set(range(len(yaml.safe_load(txt)["joints"])))
    shutil.rmtree(pkg / "urdf")
    rows = _live_rows(str(pkg), txt)
    assert rows == built
    assert rows.child_rows == built.child_rows
