"""An edit of a row that merges an anchor (``<<: *name``) is written in the
row and leaves the anchor as it was, with libyaml and with the Python loader.

PyYAML's ``flatten_mapping`` rewrites a mapping node in place when it holds
a merge key, so a node tree that has also been turned into data holds the
anchor's pairs in the row's node; an edit placed by that tree lands in the
anchor and changes every row that uses it.
"""

import pytest
import yaml

from sw2robot.exporter import jointcfg
from sw2robot.exporter.jointsdoc import JointsDoc

ANCHOR = """\
d: &d
  type: revolute
  lower: -1
  upper: 1
"""

TEXT = ANCHOR + """\
joints:
- parent: base
  child: arm
  <<: *d
- parent: arm
  child: plate
  lower: 0
"""

PLATE = """\
- parent: arm
  child: plate
  lower: 0
"""

EDITS = {
    "set_row_value": (
        lambda doc: doc.set_row_value(0, "lower", -2),
        "- parent: base\n  child: arm\n  <<: *d\n  lower: -2\n"),
    "remove_row_key": (
        lambda doc: doc.remove_row_key(0, "type"),
        "- parent: base\n  child: arm\n  <<: *d\n"),
    "new_key": (
        lambda doc: doc.set_row_value(0, "effort", 5),
        "- parent: base\n  child: arm\n  <<: *d\n  effort: 5\n"),
    "reverse_row": (
        lambda doc: doc.reverse_row(0),
        "- parent: arm\n  child: base\n"
        "  name: base__arm  # id kept when the row was reversed\n"
        "  <<: *d\n"),
    "swap_parent_child": (
        lambda doc: doc.swap_parent_child(0),
        "- parent: arm\n  child: base\n  <<: *d\n"),
}

LOADERS = [
    pytest.param("libyaml", marks=pytest.mark.skipif(
        not hasattr(yaml, "CSafeLoader"), reason="no libyaml")),
    "python",
]


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("edit", sorted(EDITS))
def test_edit_of_a_merging_row_keeps_the_anchor(monkeypatch, loader, edit):
    if loader == "python":
        monkeypatch.setattr(jointcfg, "_CStrictLoader", None)
        monkeypatch.setattr(jointcfg, "_CCollectingLoader", None)
    do, row = EDITS[edit]
    doc = JointsDoc(TEXT)
    do(doc)
    assert doc.text == ANCHOR + "joints:\n" + row + PLATE
    assert doc.data["d"] == {"type": "revolute", "lower": -1, "upper": 1}


@pytest.mark.parametrize("loader", LOADERS)
def test_two_edits_of_a_merging_row_keep_the_anchor(monkeypatch, loader):
    if loader == "python":
        monkeypatch.setattr(jointcfg, "_CStrictLoader", None)
        monkeypatch.setattr(jointcfg, "_CCollectingLoader", None)
    doc = JointsDoc(TEXT)
    doc.set_row_value(0, "lower", -2)
    doc.set_row_value(0, "lower", -3)
    doc.remove_row_key(0, "lower")
    assert doc.text == TEXT
