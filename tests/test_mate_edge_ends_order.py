"""An extraction writes the ends of a mate edge in an order set by the names.

Adjacency keys are ``frozenset((a, b))``; their iteration order follows
Python's string hash, which changes with ``PYTHONHASHSEED``. ``a`` / ``b`` of
an edge in graph.json must not: every key is split by
``sw2robot.exporter.state.edge_ends`` (``a < b``).
"""
import ast
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPORTER = ROOT / "sw2robot" / "exporter"

_DUMP = """
import json
from sw2robot.exporter.modelparts.com_document import _mate_edges
adjacency = {
    frozenset(("base", "arm")): {"types": ["concentric", "coincident"],
                                 "axis": ([0, 0, 0], [0, 0, 1])},
    frozenset(("arm", "plate")): {"types": ["coincident"]},
    frozenset(("plate", "base")): {"types": ["distance"]},
    frozenset(("gripper", "arm")): {"types": ["lock"]},
}
print(json.dumps([[e.a, e.b, e.types] for e in _mate_edges(adjacency)]))
"""


def _dump(seed):
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    return subprocess.run([sys.executable, "-c", _DUMP], cwd=ROOT, env=env,
                          capture_output=True, text=True, check=True).stdout


def test_mate_edges_same_under_every_hash_seed():
    outs = {_dump(seed) for seed in range(1, 7)}
    assert len(outs) == 1, outs
    import json
    edges = json.loads(outs.pop())
    assert all(a < b for a, b, _types in edges)
    # the list of edges and the mate types keep their order
    assert [t for _a, _b, t in edges] == [["concentric", "coincident"],
                                          ["coincident"], ["distance"],
                                          ["lock"]]


def test_edge_ends_orders_by_name():
    from sw2robot.exporter.state import edge_ends
    assert edge_ends(frozenset(("plate", "arm"))) == ("arm", "plate")


def _unpacks_whole_key(node):
    """``a, b = tuple(x)`` or ``a, b = list(x)``: the order of a set.

    A bare ``a, b = key`` is not flagged: the exporter unpacks plain tuple
    keys that way, and a frozenset key is split by ``edge_ends`` only."""
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Tuple)
            and len(node.targets[0].elts) == 2):
        return False
    v = node.value
    return (isinstance(v, ast.Call) and isinstance(v.func, ast.Name)
            and v.func.id in ("tuple", "list") and len(v.args) == 1)


# (file, function) allowed to take the set order. The row signs of the global
# solve follow it on purpose for now: a later verdict depends on them.
_ALLOWED = {("sw2robot/exporter/modelparts/solver.py", "system")}


def _functions_and_nodes(tree):
    """``(name of the innermost enclosing function, node)`` for every node."""
    stack = [(None, tree)]
    while stack:
        func, node = stack.pop()
        yield func, node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func = node.name
        stack.extend((func, child) for child in ast.iter_child_nodes(node))


def test_no_set_unpacked_in_exporter():
    found = []
    for path in EXPORTER.rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for func, node in _functions_and_nodes(tree):
            if _unpacks_whole_key(node) and (rel, func) not in _ALLOWED:
                found.append(f"{rel}:{node.lineno}")
    assert not found, ("split frozenset keys with state.edge_ends: "
                       + ", ".join(found))
