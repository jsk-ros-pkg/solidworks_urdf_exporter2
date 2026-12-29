"""A package with two saved configurations, for verify_configuration.mjs.

Copies the bundled quadruped example into ``out`` and saves it as two
configurations the way ``extract --all-configurations`` does: ``Default``
(the whole robot) and ``Three legs`` (one leg suppressed), then builds the
package on ``Default`` with the example's joint config.  No SolidWorks.

    uv run python tests/e2e/configuration_fixture.py <out>
"""
import json
import shutil
import sys
from pathlib import Path

from sw2robot.exporter import snapshots
from sw2robot.exporter.export import build

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "quadruped"
DROPPED = {"thigh-4", "shin-4"}
NAMES = ("Default", "Three legs")


def main(out):
    """Write the two-configuration package to ``out`` (must not exist)."""
    out = Path(out)
    out.mkdir(parents=True)
    graph = json.loads((EXAMPLE / "graph.json").read_bytes())
    paths = {name: f"{snapshots.STORE}/{i}" for i, name in enumerate(NAMES)}
    for name, rel in paths.items():
        state = dict(graph, configuration=name, configurations=list(NAMES))
        if name == "Three legs":
            state["components"] = [c for c in graph["components"]
                                   if c["name"] not in DROPPED]
            state["edges"] = [e for e in graph["edges"]
                              if not {e["a"], e["b"]} & DROPPED]
            # the extractor skips a suppressed component everywhere: no
            # record of the graph names it
            state["deep_worlds"] = {
                k: v for k, v in graph.get("deep_worlds", {}).items()
                if k.split("/")[0] not in DROPPED}
        shutil.copytree(EXAMPLE / "meshes", out / rel / "meshes")
        (out / rel / "graph.json").write_text(json.dumps(state), encoding="utf-8")
    index = {"active": NAMES[0], "snapshots": paths}
    snapshots.write(out, index)
    snapshots.activate(out, index)
    shutil.copy2(EXAMPLE / "quadruped.joints.yaml", out / "quadruped.joints.yaml")
    build(str(out), config_path=str(out / "quadruped.joints.yaml"),
          check_geometry=False)


if __name__ == "__main__":
    main(sys.argv[1])
