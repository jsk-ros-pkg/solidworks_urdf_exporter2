"""A joint edit is not saved in a row the build skips.

Excluding a link re-attaches its children by fixed joints the build makes;
the joints.yaml row from the excluded link to a child stays (restoring the
link brings it back) but matches no links.  Per-joint edits found that row
by its child alone and answered as applied, while the joint stayed as it was.
"""

from test_config_invariants import (
    ROOT,
    _build,
    _copy_example,
    _ok,
    _post,
    _serve,
    _served,
)

EXAMPLE = ROOT / "examples" / "quadruped"


def _joint_to(model, child):
    return next(j for j in model.joints.values()
                if model.names[j.child] == child)


def test_type_edit_misses_a_skipped_row(tmp_path):
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    _build(pkg)
    model = _served(pkg)
    knee = next(j for j in model.movable()
                if model.names[j.parent] != model.names[model.root])
    thigh, shin = model.names[knee.parent], model.names[knee.child]
    yml = pkg / f"{pkg.name}.joints.yaml"
    with _serve(pkg) as base:
        _ok(base, "/api/set_exclude", {"name": thigh})
        hung = _joint_to(_served(pkg), shin)
        assert hung.type == "fixed"
        text = yml.read_bytes()
        code, reply = _post(base, "/api/set_types", {"changes": [
            {"child": shin, "type": "continuous", "name": hung.name}]})
        assert code == 200 and reply["applied"] == [], reply
        assert reply["missed"] == [{"child": shin, "name": hung.name}]
        assert yml.read_bytes() == text
        assert _joint_to(_served(pkg), shin).type == "fixed"
        # a joint the build makes from its row is edited as before
        other = next(j for j in _served(pkg).movable())
        name = _served(pkg).names[other.child]
        _ok(base, "/api/set_types", {"changes": [
            {"child": name, "type": "continuous", "name": other.name}]})
        assert _joint_to(_served(pkg), name).type == "continuous"
