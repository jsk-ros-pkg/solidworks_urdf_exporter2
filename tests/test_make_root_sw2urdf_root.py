"""Make root refuses a root the build would not take.

On a robot whose links come from the SW2URDF add-in configuration, the
add-in's root stays whatever ``base:`` says.  Writing the re-rooted rows
then turned the ranges of the joints on the path round while the joints
themselves kept their direction.  The editor refuses instead and leaves
joints.yaml as it was; a ``base:`` the build does not follow is warned of.
"""
import contextlib
import io
import shutil

from lf_files import write_lf
from test_config_invariants import (
    ROOT,
    _build,
    _post,
    _serve,
    _urdf_path,
)

FIXTURE = ROOT / "tests" / "fixtures" / "ros_examples" / "ORIGINAL_3_DOF_ARM"


def _package(tmp_path):
    pkg = tmp_path / FIXTURE.name
    shutil.copytree(FIXTURE, pkg)
    from sw2robot.exporter.export import build

    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), check_geometry=False)
    return pkg


def test_make_root_refused_where_the_addin_keeps_its_root(tmp_path):
    pkg = _package(tmp_path)
    yml = pkg / f"{pkg.name}.joints.yaml"
    text, urdf = yml.read_bytes(), _urdf_path(pkg).read_bytes()
    with _serve(pkg) as base:
        code, reply = _post(base, "/api/set_base", {"link": "link2"})
    assert code == 409, reply
    assert "base_link" in reply["error"]
    assert yml.read_bytes() == text
    assert _urdf_path(pkg).read_bytes() == urdf


def test_ignored_base_is_warned_of(tmp_path):
    pkg = _package(tmp_path)
    yml = pkg / f"{pkg.name}.joints.yaml"
    write_lf(yml, yml.read_text(encoding="utf-8").replace(
        "\nbase: base_link\n", "\nbase: link2\n"))
    log = _build(pkg)
    assert "base 'link2' ignored" in log
    assert "'base_link'" in log
