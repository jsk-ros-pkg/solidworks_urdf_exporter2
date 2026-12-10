"""Marking the mass of a link that is not a part as reviewed is refused.

Only a part's SolidWorks mass can be a default the export gate flags; a
``mirror_limbs:`` copy takes its source's mass and a port has none.  The
mark was saved and answered as done, but the editor never showed it.
"""

from test_config_invariants import (
    ROOT,
    _build,
    _copy_example,
    _get,
    _ok,
    _post,
    _serve,
    _served,
)

EXAMPLE = ROOT / "examples" / "hook_robot"


def test_mass_reviewed_refuses_a_link_with_no_part(tmp_path):
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    _build(pkg)
    model = _served(pkg)
    limb = model.movable()[0].child
    yml = pkg / f"{pkg.name}.joints.yaml"
    with _serve(pkg) as base:
        _ok(base, "/api/set_mirror_limb", {
            "link": model.names[limb], "on": True, "plane": "xz",
            "prefix": "gen_"})
        _ok(base, "/api/add_port", {"link": model.names[model.root],
                                    "name": "probe_port"})
        gen = next(n for n in _served(pkg).names.values()
                   if n.startswith("gen_"))
        for name in (gen, "probe_port"):
            text = yml.read_bytes()
            code, reply = _post(base, "/api/set_mass_reviewed",
                                {"link": name, "reviewed": True})
            assert code == 400, (name, reply)
            assert "not a part" in reply["error"]
            assert yml.read_bytes() == text
        # a part is marked, and shown, as before
        part = model.names[limb]
        _ok(base, "/api/set_mass_reviewed", {"link": part, "reviewed": True})
        assert _get(base, "/api/components")["links"][part]["reviewed"]
