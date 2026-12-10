"""Make root keeps the axis of a row that gives ``axis_dir`` and no
``axis_point``.

The build runs such a row's axis through its child's origin.  Make root
swaps the row's ends, so without the point written the axis would run
through the other part's origin and the joint would turn about another
line.
"""

import numpy as np
import pytest
from test_config_invariants import (
    ROOT,
    _build,
    _copy_example,
    _fk,
    _ok,
    _part_poses,
    _random_q,
    _reroot_sign,
    _serve,
    _served,
)

EXAMPLE = ROOT / "examples" / "quadruped"


def _rows_without_point(pkg):
    from sw2robot.exporter.jointsdoc import JointsDoc

    doc = JointsDoc.parse(
        (pkg / f"{pkg.name}.joints.yaml").read_text(encoding="utf-8"))
    return [r for r in doc.rows() if r.data.get("axis_dir") is not None
            and r.data.get("axis_point") is None]


@pytest.fixture
def pkg(tmp_path):
    out = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, out)
    _build(out)
    return out


def test_make_root_keeps_a_default_axis_point(pkg):
    rows = _rows_without_point(pkg)
    assert rows, "the example has no row with axis_dir and no axis_point"
    before = _served(pkg)
    new_root = str(rows[0].child)
    yml = pkg / f"{pkg.name}.joints.yaml"
    text = yml.read_bytes()
    with _serve(pkg) as base:
        _ok(base, "/api/set_base", {"link": before.names[new_root]})
        after = _served(pkg)
        assert after.root == new_root
        _ok(base, "/api/set_base", {"link": after.names[before.root]})
    # the parts stay put at any joint values, the turned joint at -q
    sign = _reroot_sign(before, after)
    rng = np.random.default_rng(0)
    for _ in range(4):
        q = _random_q(before, rng)
        q_after = {i: sign.get(i, 1) * v for i, v in q.items()}
        a = _part_poses(before, _fk(before, q), before.root)
        b = _part_poses(after, _fk(after, q_after), before.root)
        moved = {k: float(np.abs(a[k] - b[k]).max()) for k in a
                 if np.abs(a[k] - b[k]).max() > 1e-6}
        assert not moved, (q, moved)
    # and turning back gives back the file
    assert yml.read_bytes() == text
