"""A key added to a mapping whose last value is a list written without
indentation (``yaml.safe_dump``'s style: the dashes at the key's column)
goes after the whole list, at the mapping's indent.

The follow-up of an edit (:func:`sw2robot.editor.server.commit.follow_edit`)
adds keys such as ``rpy`` to a port in exactly that shape, so a file the
user wrote with ``safe_dump`` must take it.
"""
import contextlib
import io
from pathlib import Path

import pytest
import yaml
from configgen import copy_example
from lf_files import write_lf
from test_config_invariants import _ok, _serve

from sw2robot.exporter.jointsdoc import Flow, JointsDoc

ROOT = Path(__file__).resolve().parent.parent

SHAPES = {
    # the list is the last value of a mapping in a list item
    "item": ("ports:\n- parent: base\n  xyz:\n  - 0.1\n  - 0.2\n"
             "other: 1\n", ("ports", 0)),
    # ... at the end of the file
    "item_at_end": ("ports:\n- parent: base\n  xyz:\n  - 0.1\n  - 0.2\n",
                    ("ports", 0)),
    # mappings and lists nested two levels down
    "nested": ("collision:\n  arm:\n    primitives:\n    - name: b\n"
               "      size:\n      - 1\n      - - 2\n        - 3\n"
               "plate: 1\n", ("collision", "arm", "primitives", 0)),
    # a list of mappings as the last value
    "list_of_maps": ("ports:\n- parent: base\n  frames:\n  - name: a\n"
                     "    xyz:\n    - 1\n", ("ports", 0)),
    # comments behind the items and below the list
    "comments": ("ports:\n- parent: base\n  xyz:\n  - 0.1  # x\n"
                 "  - 0.2  # y\n  # below\n# column 0\nother: 1\n",
                 ("ports", 0)),
}


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("value", [Flow([0.0, 0.5, 1.0]), [1, 2], "z",
                                   {"k": [1, {"m": [2]}]}])
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_new_key_goes_after_an_indentless_list(shape, value, newline):
    text, path = SHAPES[shape]
    text = text.replace("\n", newline)
    want = yaml.safe_load(text)
    target = want
    for key in path:
        target = target[key]
    target["rpy"] = value.value if isinstance(value, Flow) else value
    doc = JointsDoc(text)
    doc.set_value((*path, "rpy"), value)
    assert yaml.safe_load(doc.text) == want
    assert "\n" not in doc.text.replace(newline, "")
    # and the key is written at the mapping's own indent
    mapping_col = doc._node(path).start_mark.column
    line = next(ln for ln in doc.text.split(newline) if "rpy:" in ln)
    assert len(line) - len(line.lstrip()) == mapping_col


def test_a_type_change_on_a_file_written_by_safe_dump(tmp_path):
    """fixed -> revolute moves the hook's frame; its port has no ``rpy``,
    so the follow-up adds one after the indentless ``xyz`` list."""
    from sw2robot.exporter.export import build

    pkg = tmp_path / "hook_robot"
    copy_example(ROOT / "examples" / "hook_robot", pkg)
    yml = pkg / "hook_robot.joints.yaml"
    cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
    cfg["ports"] = [{"parent": "hook_1", "name": "tip",
                     "xyz": [0.01, 0.002, 0.03]}]
    write_lf(yml, yaml.safe_dump(cfg, sort_keys=False))
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(yml), check_geometry=False)
    with _serve(pkg) as base:
        _ok(base, "/api/set_types", {"changes": [
            {"child": "hook_1", "type": "revolute"}]})
    port = yaml.safe_load(yml.read_text(encoding="utf-8"))["ports"][0]
    assert port["xyz"] != [0.01, 0.002, 0.03]
    assert len(port["rpy"]) == 3
