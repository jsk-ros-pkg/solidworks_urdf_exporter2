"""The sensor, folding and collision parts of the ROS export live once each.

``ros_export`` still hands out every name the new modules define, as the
very same objects (one cache, one lock, one pool); none of the split
modules imports ``ros_export`` (or the editor) back, and the editor
preloads each of them.
"""

import ast
import importlib
import pathlib

import pytest

from sw2robot.editor import webserver
from sw2robot.exporter import ros_export

_SPLIT = ("ros_collision", "ros_fold", "ros_progress", "ros_sensors",
          "ros_source")


def _module(name):
    return importlib.import_module(f"sw2robot.exporter.{name}")


def _tree(name):
    path = pathlib.Path(_module(name).__file__)
    return ast.parse(path.read_text(encoding="utf-8"))


def _defined(name):
    out = []
    for node in _tree(name).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out.append(node.name)
        elif isinstance(node, ast.Assign):
            out += [t.id for t in node.targets if isinstance(t, ast.Name)]
    return out


def _imported(name):
    """The modules ``name`` imports from, anywhere in the file."""
    found = set()
    for node in ast.walk(_tree(name)):
        if isinstance(node, ast.ImportFrom):
            found.add(node.module or "")
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
    return found


@pytest.mark.parametrize("name", _SPLIT)
def test_ros_export_hands_out_the_names_of_the_split_module(name):
    module = _module(name)
    names = _defined(name)
    assert names
    for attr in names:
        assert getattr(ros_export, attr) is getattr(module, attr), attr


@pytest.mark.parametrize("name", _SPLIT)
def test_split_module_imports_neither_ros_export_nor_the_editor(name):
    for mod in _imported(name):
        assert "ros_export" not in mod, (name, mod)
        assert "editor" not in mod, (name, mod)


def test_sensors_do_not_import_the_fold_or_the_collision_part():
    # the fold asks the sensor part (fold_gz_sensors moves sensors), never
    # the other way round
    mods = _imported("ros_sensors")
    assert not any("ros_fold" in m or "ros_collision" in m for m in mods)


@pytest.mark.parametrize("name", _SPLIT)
def test_the_editor_preloads_the_split_module(name):
    assert f"sw2robot.exporter.{name}" in webserver._PRELOAD_MODULES
