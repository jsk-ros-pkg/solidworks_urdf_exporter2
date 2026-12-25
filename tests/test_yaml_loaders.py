"""libyaml's loader and the Python one read a joints.yaml alike.

Every reader of a joints.yaml goes through ``jointcfg.read_yaml``, which
takes libyaml where PyYAML has it.  Its nodes, marks and data must be the
Python loader's, and an error the user sees keeps the Python wording.
"""

import pytest
import yaml

from sw2robot.exporter import jointcfg
from sw2robot.exporter.jointsdoc import JointsDoc, JointsDocError

TEXTS = [
    "base: base\njoints:\n  - parent: base\n    child: arm\n",
    "joints:\n  - parent: bäse\n    child: arm😀  # ü😀\n    lower: -1\n",
    "joints:\r\n  - parent: base\r\n    child: arm\r\n    upper: 2\r\n",
    "\ufeffbase: base\njoints:\n  - {parent: base, child: arm}\n",
    "base: base\njoints:\n  - {parent: base, child:\ufeff arm}\nend: 1\n",
    "a: 'x\ty'  # \t\nb:\n  - 2\n",
    "values: [on, 1_000, 1e3, .5, 0x1f, ~, 2001-12-14, '😀']\n",
    "text: |\n  plate 😀\n  arm\nend: \"\\U0001F600\"\n",
]


def _nodes(node):
    out, stack = [], [node]
    while stack:
        n = stack.pop()
        out.append((type(n).__name__, n.tag,
                    n.value if isinstance(n, yaml.ScalarNode) else None,
                    getattr(n, "style", None) or None,
                    n.start_mark.index, n.start_mark.line,
                    n.start_mark.column, n.end_mark.index, n.end_mark.line,
                    n.end_mark.column))
        if isinstance(n, yaml.SequenceNode):
            stack.extend(n.value)
        elif isinstance(n, yaml.MappingNode):
            for k, v in n.value:
                stack += [k, v]
    return out


@pytest.mark.parametrize("text", TEXTS)
def test_same_nodes_marks_and_data(text):
    python = yaml.compose(text, Loader=jointcfg.StrictLoader)
    assert _nodes(jointcfg.compose(text)) == _nodes(python)
    want = yaml.load(text, Loader=jointcfg.StrictLoader)
    assert jointcfg.loads(text) == want


@pytest.mark.skipif(not hasattr(yaml, "CSafeLoader"), reason="no libyaml")
def test_reads_with_libyaml_where_it_reads_alike():
    used = []
    jointcfg.read_yaml("a: 1\n", lambda ld: used.append(type(ld)))
    assert issubclass(used[0], yaml.CSafeLoader)


@pytest.mark.parametrize("text", [
    "a: [1\nb: 2\n", "a:\n\t- 1\n", "a: 1\n\tb: 2\n", "a: x\r\nb: [\r\n",
    "a: x\ud800\n"])
def test_errors_keep_the_python_wording(text):
    with pytest.raises(yaml.YAMLError) as python:
        yaml.load(text, Loader=jointcfg.StrictLoader)
    with pytest.raises(yaml.YAMLError) as ours:
        jointcfg.loads(text)
    assert str(ours.value) == str(python.value)
    with pytest.raises(JointsDocError) as doc:
        JointsDoc(text)
    assert str(python.value) in str(doc.value)


def test_repeated_key_refused_with_same_message():
    text = "joints:\n  - parent: base\n    child: arm\n    child: plate\n"
    with pytest.raises(jointcfg.ConfigError,
                       match=r"duplicate key 'child' at lines 3 and 4"):
        jointcfg.loads(text)
    with pytest.raises(jointcfg.ConfigError,
                       match=r"duplicate key 'child' at lines 3 and 4"):
        JointsDoc(text)
    assert [p[1] for p in jointcfg.text_problems(text)
            if "duplicate" in p[0]] == [
        "duplicate key 'child' at lines 3 and 4"]
