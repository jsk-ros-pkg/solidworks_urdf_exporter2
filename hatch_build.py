"""Hatchling build hook: vendor the web editor's browser libraries.

Runs ``sw2robot/editor/vendor_fetch.py`` before every wheel, sdist and editable
build, so ``sw2robot/editor/web/vendor/`` (gitignored) is populated in the
source tree.  ``[tool.hatch.build] artifacts`` in pyproject.toml then puts the
files into the wheel and sdist despite the gitignore.  A wheel built from the
sdist finds the files and the stamp already there and needs no network.
"""
from __future__ import annotations

import importlib.util
import os

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

FETCHER = os.path.join("sw2robot", "editor", "vendor_fetch.py")


def _load_fetcher(root):
    # by path: importing ``sw2robot`` would need its dependencies, which are
    # not installed in the isolated build environment
    path = os.path.join(root, FETCHER)
    spec = importlib.util.spec_from_file_location("_sw2robot_vendor_fetch", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VendorWebDepsHook(BuildHookInterface):
    """Fetch and verify the pinned npm tarballs listed in web/vendor.json."""

    PLUGIN_NAME = "custom"

    def initialize(self, version, build_data):
        fetcher = _load_fetcher(self.root)
        try:
            fetcher.fetch(log=self.app.display_info)
        except fetcher.VendorError as e:
            raise RuntimeError(
                f"sw2robot: could not vendor the web editor's three.js / "
                f"urdf-loader files: {e}") from e
        missing = fetcher.missing_files()
        if missing:
            raise RuntimeError(f"sw2robot: vendored files still missing: {missing}")
