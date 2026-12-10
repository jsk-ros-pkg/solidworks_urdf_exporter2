"""Make root refuses a link that is not a part.

A ``mirror_limbs:`` copy, a port or a frame is a link of the URDF without a
part of its own; ``base:`` names a part, so the build would keep the old
root.  The editor says so instead of answering as if it had re-rooted.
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


def test_make_root_refuses_a_generated_link(tmp_path):
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    _build(pkg)
    model = _served(pkg)
    limb = model.movable()[0].child
    with _serve(pkg) as base:
        _ok(base, "/api/set_mirror_limb", {
            "link": model.names[limb], "on": True, "plane": "xz",
            "prefix": "gen_"})
        mirrored = _served(pkg)
        gen = next(n for n in mirrored.names.values() if n.startswith("gen_"))
        yml = pkg / f"{pkg.name}.joints.yaml"
        text, urdf = yml.read_bytes(), _urdf_path(pkg).read_bytes()
        code, reply = _post(base, "/api/set_base", {"link": gen})
    assert code == 400, reply
    assert "not a part" in reply["error"]
    assert yml.read_bytes() == text
    assert _urdf_path(pkg).read_bytes() == urdf
