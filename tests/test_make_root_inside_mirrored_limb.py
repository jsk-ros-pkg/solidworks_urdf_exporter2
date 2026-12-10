"""Make root refuses a link inside a limb ``mirror_limbs:`` copies.

The copy is the limb's root and everything below it.  With one of its links
made the root, the limb's root row turns around and the rest of the robot
hangs below the limb, so the copy would reflect the whole robot.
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

EXAMPLE = ROOT / "examples" / "quadruped"


def test_make_root_refuses_a_link_of_a_mirrored_limb(tmp_path):
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    _build(pkg)
    model = _served(pkg)
    limb = next(j.child for j in model.movable() if j.parent == model.root)
    below = next(j.child for j in model.joints.values() if j.parent == limb)
    with _serve(pkg) as base:
        _ok(base, "/api/set_mirror_limb", {
            "link": model.names[limb], "on": True, "plane": "xz",
            "prefix": "gen_"})
        yml = pkg / f"{pkg.name}.joints.yaml"
        text, urdf = yml.read_bytes(), _urdf_path(pkg).read_bytes()
        for link in (limb, below):
            code, reply = _post(base, "/api/set_base",
                                {"link": model.names[link]})
            assert code == 409, (link, reply)
            assert "mirror" in reply["error"]
    assert yml.read_bytes() == text
    assert _urdf_path(pkg).read_bytes() == urdf


def test_make_root_refuses_a_limb_root_on_the_mirror_plane(tmp_path):
    """Reflected through the base link's xy plane, the limb's root has its
    origin on that plane, so the new base link keeps the plane.  Make root
    is refused all the same, by the limb it is in, not by the plane."""
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    _build(pkg)
    model = _served(pkg)
    limb = next(j.child for j in model.movable() if j.parent == model.root)
    with _serve(pkg) as base:
        _ok(base, "/api/set_mirror_limb", {
            "link": model.names[limb], "on": True, "plane": "xy",
            "prefix": "gen_"})
        yml = pkg / f"{pkg.name}.joints.yaml"
        text = yml.read_bytes()
        code, reply = _post(base, "/api/set_base",
                            {"link": model.names[limb]})
    assert code == 409, reply
    assert "mirror_limbs copies from" in reply["error"], reply
    assert yml.read_bytes() == text
