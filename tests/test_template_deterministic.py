"""The joint config template is the same text in every process.

Python randomises string hashing per process (``PYTHONHASHSEED``), so any
output assembled by iterating a set or a frozenset of names can change from
one build to the next.  The template a build writes is compared across two
processes with different hash seeds.
"""
import os
import subprocess
import sys
import textwrap

import pytest

SCRIPT = textwrap.dedent("""
    import sys
    import numpy as np
    import trimesh
    from sw2robot.exporter.export import build
    from sw2robot.exporter.graph_builder import GraphBuilder

    g = GraphBuilder("chain", cad="trimesh")
    box = trimesh.creation.box((0.03, 0.03, 0.02))
    g.add_part("p0", box, fixed=True, density=1000)
    for i in range(1, 12):
        T = np.eye(4)
        T[2, 3] = 0.03 * i
        g.add_part(f"p{i}", box, pose=T, density=1000)
        g.add_joint(f"p{i - 1}", f"p{i}", "revolute", axis_dir=[0, 0, 1],
                    axis_point=[0, 0, 0.03 * i], lower=-1, upper=1)
    pkg = g.write(sys.argv[1])
    build(pkg, check_geometry=False)
""")


def _template(tmp_path, seed):
    out = tmp_path / f"seed{seed}"
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    r = subprocess.run([sys.executable, "-c", SCRIPT, str(out)], env=env,
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        pytest.fail(f"build failed (PYTHONHASHSEED={seed}):\n{r.stderr}")
    return (out / "chain" / "chain.joints.yaml").read_text(encoding="utf-8")


def test_template_does_not_depend_on_hash_seed(tmp_path):
    a = _template(tmp_path, 1)
    for seed in (2, 3):
        assert _template(tmp_path, seed) == a, (
            f"joints.yaml template differs between PYTHONHASHSEED=1 and "
            f"{seed}")
