"""A check that needs the link table refuses an edit when the table cannot
be made, instead of judging it without the table.

The link table of a package (which link holds which part, which parts are
excluded, which frames a link owns) is rebuilt from graph.json and
joints.yaml when the build wrote none for the served URDF.  With a
joints.yaml the build refuses it cannot be made.  The editor used to print
that on its stdout and go on with an empty table, so an exclusion was judged
as if no link held a part.  Now the package still opens, the table raises a
``PackageFileError`` naming joints.yaml and the cause, an edit whose check
needs it is refused with that reason and nothing saved, and an edit that
repairs the file is kept.
"""
import contextlib
import io
import pathlib

import pytest
from test_broken_package_file_answers import ROBOT, _package

from sw2robot.editor.server.commit import (
    Robot,
    edit_package,
    want_links,
)
from sw2robot.exporter.link_table import table_path
from sw2robot.exporter.package_file import PackageFileError

BROKEN = "joints: [\n"


def _broken(tmp_path):
    cfg = _package(tmp_path / ROBOT)
    pkg = cfg.parent
    urdf = next(pathlib.Path(pkg).rglob(f"{ROBOT}.urdf"))
    # a package whose build wrote no table: it is made from joints.yaml
    pathlib.Path(table_path(str(urdf))).unlink()
    good = cfg.read_text(encoding="utf-8")
    cfg.write_text(BROKEN, encoding="utf-8", newline="\n")
    return str(pkg), str(cfg), urdf.relative_to(pkg).as_posix(), good


def test_the_robot_opens_and_its_table_says_why_it_is_missing(tmp_path):
    pkg, cfg, urdf_rel, _good = _broken(tmp_path)
    robot = Robot.served(pkg, urdf_rel)
    assert {"arm", "plate"} <= set(robot.links)
    with pytest.raises(PackageFileError) as e:
        _ = robot.table
    assert e.value.path == cfg
    assert "link table" in str(e.value)
    with pytest.raises(PackageFileError):
        robot.links_of_part("arm-1")


def test_an_edit_whose_check_needs_the_table_is_refused(tmp_path):
    pkg, cfg, urdf_rel, _good = _broken(tmp_path)
    want = want_links("arm-1", ["arm-1"],
                      lambda _b, a: not a.links_of_part("arm-1"))
    with pytest.raises(PackageFileError) as e:
        edit_package(pkg, cfg, BROKEN + "# reviewed\n", "review",
                     urdf_rel, kind="review", wants=[want])
    assert e.value.path == cfg
    assert pathlib.Path(cfg).read_text(encoding="utf-8") == BROKEN


def test_an_edit_that_repairs_the_file_is_kept(tmp_path):
    pkg, cfg, urdf_rel, good = _broken(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        result = edit_package(pkg, cfg, good, "repair", urdf_rel,
                              kind="joint")
    assert result.error is None
    assert pathlib.Path(cfg).read_text(encoding="utf-8") == good
    assert Robot.served(pkg, urdf_rel).links_of_part("arm-1") == {"arm"}
