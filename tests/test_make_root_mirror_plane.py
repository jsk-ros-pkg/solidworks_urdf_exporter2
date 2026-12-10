"""Make root keeps a mirrored limb where it was.

``mirror_limbs:`` reflects a limb through a plane of the base link's frame.
Make root changes the base link, so the entry must name the new base link's
plane that is the same plane, or Make root is refused when there is none.
"""

import shutil

import numpy as np
import pytest
from test_config_invariants import (
    ROOT,
    _build,
    _copy_example,
    _fk,
    _part_poses,
    _post,
    _serve,
    _served,
    _urdf_path,
)

PREFIX = "gen_"


@pytest.fixture(scope="module", params=["fingertip", "quadruped"])
def mirrored(request, tmp_path_factory):
    ex = ROOT / "examples" / request.param
    pkg = tmp_path_factory.mktemp(ex.name) / ex.name
    _copy_example(ex, pkg)
    _build(pkg)
    model = _served(pkg)
    with _serve(pkg) as base:
        for j in sorted(model.movable(), key=lambda j: j.name):
            code, _reply = _post(base, "/api/set_mirror_limb", {
                "link": model.names[j.child], "on": True, "plane": "xz",
                "prefix": PREFIX})
            if code == 200:
                return pkg, j.child
    pytest.fail("the editor mirrored no limb")


def test_make_root_keeps_the_mirrored_limb(mirrored, tmp_path):
    start, limb = mirrored
    model = _served(start)
    below = {limb}
    for _ in model.joints:
        below |= {j.child for j in model.joints.values() if j.parent in below}
    keys = [k for k in sorted(model.parts) if k not in below
            and k != model.root and not model.names[k].startswith(PREFIX)]
    outcomes = {}
    for key in keys:
        pkg = tmp_path / key / start.name
        shutil.copytree(start, pkg)
        yml = pkg / f"{pkg.name}.joints.yaml"
        text, urdf = yml.read_bytes(), _urdf_path(pkg).read_bytes()
        with _serve(pkg) as base:
            code, reply = _post(base, "/api/set_base",
                                {"link": model.names[key]})
        if code != 200:
            assert code == 409 and "mirror" in reply["error"], (key, reply)
            assert yml.read_bytes() == text and \
                _urdf_path(pkg).read_bytes() == urdf, key
            outcomes[key] = "refused"
            continue
        after = _served(pkg)
        a = _part_poses(model, _fk(model, {}), model.root)
        b = _part_poses(after, _fk(after, {}), model.root)
        assert set(a) == set(b), (key, sorted(set(a) ^ set(b)))
        moved = {k: float(np.abs(a[k] - b[k]).max()) for k in a
                 if np.abs(a[k] - b[k]).max() > 1e-5}
        assert not moved, (key, reply, moved)
        outcomes[key] = "kept"
    print(start.name, outcomes)
    assert outcomes
