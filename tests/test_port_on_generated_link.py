"""A port on a link ``mirror_limbs:`` generates is built.

The build resolves the config's ports before it mirrors limbs; a port on a
generated link used to be skipped with a warning while the editor answered
that it was added.
"""

import numpy as np
from test_config_invariants import (
    ROOT,
    _build,
    _copy_example,
    _ok,
    _rpy,
    _serve,
    _served,
    _urdf_path,
)

EXAMPLE = ROOT / "examples" / "hook_robot"


def test_port_on_a_generated_link(tmp_path):
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    _build(pkg)
    model = _served(pkg)
    limb = model.movable()[0].child
    xyz, rpy = [0.01, -0.02, 0.005], [0.3, -0.4, 1.0]
    with _serve(pkg) as base:
        _ok(base, "/api/set_mirror_limb", {
            "link": model.names[limb], "on": True, "plane": "xz",
            "prefix": "gen_"})
        mirrored = _served(pkg)
        gen = next(k for k, n in mirrored.names.items()
                   if n.startswith("gen_"))
        _ok(base, "/api/add_port", {"link": mirrored.names[gen],
                                    "name": "probe_port", "xyz": xyz,
                                    "rpy": rpy})
    served = _served(pkg)
    rebuilt_dir = tmp_path / "rebuilt" / pkg.name
    import shutil
    shutil.copytree(pkg, rebuilt_dir)
    _build(rebuilt_dir)
    want = np.eye(4)
    want[:3, :3] = _rpy(rpy)
    want[:3, 3] = xyz
    for model in (served, _served(rebuilt_dir)):
        port = next((k for k, n in model.names.items() if n == "probe_port"),
                    None)
        assert port is not None, sorted(model.names.values())
        joint = model.by_child(port)
        assert joint.parent == gen
        np.testing.assert_allclose(joint.origin, want, atol=1e-5)
    assert _urdf_path(pkg).exists()
