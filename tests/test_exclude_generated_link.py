"""Excluding a link that is not a part is refused.

``exclude:`` names parts of the assembly.  A ``mirror_limbs:`` copy has no
part of its own, so the build would keep it; the editor says so instead of
answering as if it were gone.
"""

from test_config_invariants import (
    ROOT,
    _build,
    _copy_example,
    _ok,
    _post,
    _serve,
    _served,
    _urdf_path,
)

EXAMPLE = ROOT / "examples" / "hook_robot"


def test_exclude_refuses_a_generated_link(tmp_path):
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    _build(pkg)
    model = _served(pkg)
    limb = model.movable()[0].child
    with _serve(pkg) as base:
        _ok(base, "/api/set_mirror_limb", {
            "link": model.names[limb], "on": True, "plane": "xz",
            "prefix": "gen_"})
        gen = next(n for n in _served(pkg).names.values()
                   if n.startswith("gen_"))
        yml = pkg / f"{pkg.name}.joints.yaml"
        text, urdf = yml.read_bytes(), _urdf_path(pkg).read_bytes()
        code, reply = _post(base, "/api/set_exclude", {"name": gen})
        assert code == 400, reply
        assert "not a part" in reply["error"]
        assert yml.read_bytes() == text
        assert _urdf_path(pkg).read_bytes() == urdf
        # a part is still excluded as before
        _ok(base, "/api/set_exclude", {"name": model.names[limb]})
    assert limb not in _served(pkg).names
