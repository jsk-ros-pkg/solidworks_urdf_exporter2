"""A port on another port is refused.

The build resolves a port's parent among the model's links; another port
(or a CAD frame) is not one, so the port was skipped with a warning while
the editor answered that it was added.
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

EXAMPLE = ROOT / "examples" / "hook_robot"


def test_add_port_refuses_a_port_parent(tmp_path):
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    _build(pkg)
    model = _served(pkg)
    yml = pkg / f"{pkg.name}.joints.yaml"
    with _serve(pkg) as base:
        _ok(base, "/api/add_port", {"link": model.names[model.root],
                                    "name": "tool_a"})
        text = yml.read_bytes()
        code, reply = _post(base, "/api/add_port", {"link": "tool_a",
                                                    "name": "tool_b"})
        assert code == 400, reply
        assert "port or a frame" in reply["error"]
        assert yml.read_bytes() == text
        # a port on a part is added as before
        leaf = model.names[model.movable()[0].child]
        _ok(base, "/api/add_port", {"link": leaf, "name": "tool_c"})
    assert "tool_c" in _served(pkg).names.values()
