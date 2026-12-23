"""``sw2robot.exporter.model`` re-exports the build steps of ``modelparts``."""

import importlib.resources
import subprocess
import sys

import pytest

from sw2robot.exporter import model
from sw2robot.exporter.model import Component, build_tree, is_fastener_part
from sw2robot.exporter.modelparts import com_parts

MODULES = ["records", "hardware", "mass", "com_parts", "com_document", "limits",
           "solver", "loops", "tree", "config_tree", "sw2urdf", "expand",
           "assemble"]


@pytest.mark.parametrize("name", MODULES)
def test_each_module_imports_first_in_a_fresh_interpreter(name):
    # an import cycle between the modules shows only when one is imported first
    run = subprocess.run(
        [sys.executable, "-c", f"import sw2robot.exporter.modelparts.{name}"],
        capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_every_exported_name_is_the_object_its_module_holds():
    for name in model.__all__:
        assert getattr(model, name) is not None, name
    assert model.build_tree is build_tree
    assert model.Component is Component


def test_model_reads_the_dof_flag_extract_graph_rebinds(monkeypatch):
    # extract_graph rebinds com_parts._DOF_ACTIVE with ``global``; model must
    # show the current value, not the one it had when model was imported
    monkeypatch.setattr(com_parts, "_DOF_ACTIVE", True)
    assert model._DOF_ACTIVE is True
    monkeypatch.setattr(com_parts, "_DOF_ACTIVE", False)
    assert model._DOF_ACTIVE is False


def test_fastener_words_load_from_the_exporter_data_folder():
    # the word list lives in sw2robot/exporter/data, one package above
    assert is_fastener_part("bolt_1", "parts/bolt.SLDPRT")
    assert not is_fastener_part("arm_1", "parts/arm.SLDPRT")


def test_fastener_words_reader_lives_in_the_package_that_holds_the_data():
    # _load_word_patterns reads data/ from its own module's package, so it
    # must sit in sw2robot.exporter (not in modelparts, which has no data/)
    module = sys.modules[model._load_word_patterns.__module__]
    data = importlib.resources.files(module.__package__) / "data"
    assert (data / module._FASTENER_WORDS_FILE).is_file()
    patterns = model._load_word_patterns()
    assert patterns["fastener"].search("base_bolt")
    assert not patterns["fastener"].search("arm_plate")


def test_fastener_words_module_imports_first_in_a_fresh_interpreter():
    run = subprocess.run(
        [sys.executable, "-c", "import sw2robot.exporter.fastener_words"],
        capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
