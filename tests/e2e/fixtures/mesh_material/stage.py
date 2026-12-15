"""Stage the mesh_material e2e package into a directory the editor serves.

The wheel mesh is not kept a second time under tests/e2e: it is copied from
the 4_WHEELER example fixture, and its glTF twin is converted from it here.

Usage::

    python tests/e2e/fixtures/mesh_material/stage.py OUT_DIR
"""

import argparse
import shutil
from pathlib import Path

import trimesh

HERE = Path(__file__).resolve().parent
WHEEL = (HERE.parents[2] / "fixtures" / "ros_examples" / "4_WHEELER"
         / "meshes" / "c_4_WHEELER_WHEEL_1.3dxml")
# 3DXML lengths are millimetres, URDF meshes are metres
MM_TO_M = 0.001


def stage(out_dir):
    """Write the fixture package with its meshes into ``out_dir``.

    Parameters
    ----------
    out_dir : pathlib.Path
        Package directory to create; an existing one is replaced.

    Returns
    -------
    pathlib.Path
        The staged package directory.
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(HERE / "urdf", out_dir / "urdf")
    meshes = out_dir / "meshes"
    meshes.mkdir()
    shutil.copyfile(WHEEL, meshes / "wheel.3dxml")
    scene = trimesh.load(WHEEL, force="scene")
    scene.apply_scale(MM_TO_M)
    scene.export(meshes / "wheel.glb", file_type="glb")
    return out_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    print(stage(args.out_dir))


if __name__ == "__main__":
    main()
