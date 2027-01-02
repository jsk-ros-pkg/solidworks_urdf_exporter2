"""Export fixed and movable versions of the official hook_robot example."""

import shutil
import subprocess
import sys
from pathlib import Path

import yaml


def main(workspace):
    workspace.mkdir(parents=True)
    example = Path(__file__).resolve().parents[2] / "examples" / "hook_robot"
    for variant in ("fixed", "movable"):
        name = f"hook_{variant}"
        source = workspace / "fixtures" / name
        shutil.copytree(example, source)
        config = source / "hook_robot.joints.yaml"
        if variant == "fixed":
            data = yaml.safe_load(config.read_text(encoding="utf-8"))
            for joint in data["joints"]:
                joint["type"] = "fixed"
                joint.pop("lower", None)
                joint.pop("upper", None)
            config.write_text(yaml.safe_dump(data), encoding="utf-8")
        subprocess.run(
            [sys.executable, "-m", "sw2robot.exporter.build", str(source),
             "--config", str(config), "--ros2", "--ros-pkg-name", f"{name}_description"],
            check=True,
        )
        target = workspace / "src" / f"{name}_description"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(source.parent / target.name, target)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
