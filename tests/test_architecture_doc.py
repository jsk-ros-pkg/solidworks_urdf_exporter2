"""ARCHITECTURE.md says what the code is; these checks hold it to that.

* Every name in backticks that has the form of a module, a function or a
  file of the repository (``sw2robot.a.b``, ``sw2robot.a.b.func``,
  ``sw2robot/a/``, ``tests/test_x.py``, ``tests/test_x.py::test_y``) exists.
* The layer rules of the document's ``layers`` block hold.
* The import cycles are the ones of the document's ``cycles`` block: a new
  cycle, or a module that joins one, fails, and so does a listed module that
  is no longer in a cycle, so that the list only shrinks.
* Every module of ``sw2robot/exporter`` and ``sw2robot/editor`` has a place
  in the document: named on its own, by its sub-package's folder, or in a
  cycle group.

Standard library only: the sources are read with ``ast``, nothing is
imported.  The last tests run each check on small made-up sources with the
fault in them.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "ARCHITECTURE.md"
#: the packages whose every module the document places
COVERED = ("sw2robot.exporter", "sw2robot.editor")
#: a folder names its modules only below these (naming one of them alone
#: would place everything)
TOO_WIDE = {"sw2robot", "sw2robot.exporter", "sw2robot.editor"}

_DOTTED = re.compile(r"sw2robot(\.\w+)*")
_PATH = re.compile(r"(sw2robot|tests)(/[\w.-]+)*/?(::\w+)?")
WHAT_TO_DO = ("Fix the name or the code, or change ARCHITECTURE.md in the "
              "same pull request.")


# --------------------------------------------------------------- the code --

def module_sources(root):
    """``{module: (path, source, is_package)}`` of every module under
    ``root/sw2robot``."""
    out = {}
    for path in sorted((root / "sw2robot").rglob("*.py")):
        parts = list(path.relative_to(root).with_suffix("").parts)
        is_pkg = parts[-1] == "__init__"
        if is_pkg:
            parts = parts[:-1]
        out[".".join(parts)] = (path.relative_to(root).as_posix(),
                                path.read_text(encoding="utf-8"), is_pkg)
    return out


def _type_checking(node):
    test = node.test
    return ((isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
            or (isinstance(test, ast.Attribute)
                and test.attr == "TYPE_CHECKING"))


def _nodes(tree):
    """Every node of ``tree``, function bodies included, but not the body
    of an ``if TYPE_CHECKING:``."""
    todo = [tree]
    while todo:
        node = todo.pop()
        yield node
        if isinstance(node, ast.If) and _type_checking(node):
            todo.extend(node.orelse)
            continue
        todo.extend(ast.iter_child_nodes(node))


def _known(name, modules):
    while name and name not in modules:
        name = name.rpartition(".")[0]
    return name or None


def import_graph(sources):
    """``{module: {imported module: line}}`` among the modules of
    ``sources`` (as :func:`module_sources` gives them).

    ``import a.b`` counts as an import of ``a.b``; ``from a import b`` of
    the module ``a.b`` when there is one, else of ``a``.  Imports inside
    functions count; imports under ``if TYPE_CHECKING:`` do not."""
    graph = {}
    for mod, (_path, text, is_pkg) in sources.items():
        pkg = mod if is_pkg else mod.rpartition(".")[0]
        found = {}
        for node in _nodes(ast.parse(text)):
            targets = []
            if isinstance(node, ast.Import):
                targets = [_known(a.name, sources) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = pkg.split(".")
                    parts = parts[:len(parts) - node.level + 1]
                    base = ".".join(parts + ([node.module] if node.module
                                             else []))
                else:
                    base = node.module or ""
                for a in node.names:
                    sub = f"{base}.{a.name}"
                    targets.append(sub if sub in sources
                                   else _known(base, sources))
            for t in targets:
                if t and t != mod:
                    found.setdefault(t, node.lineno)
        graph[mod] = found
    return graph


def cycles(graph):
    """The strongly connected groups of more than one module (Tarjan)."""
    index, low, stack, on, out = {}, {}, [], set(), []
    for start in sorted(graph):
        if start in index:
            continue
        work = [(start, iter(sorted(graph[start])))]
        index[start] = low[start] = len(index)
        stack.append(start)
        on.add(start)
        while work:
            node, it = work[-1]
            nxt = next(it, None)
            if nxt is not None:
                if nxt not in graph:
                    continue
                if nxt not in index:
                    index[nxt] = low[nxt] = len(index)
                    stack.append(nxt)
                    on.add(nxt)
                    work.append((nxt, iter(sorted(graph[nxt]))))
                elif nxt in on:
                    low[node] = min(low[node], index[nxt])
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                group = set()
                while True:
                    m = stack.pop()
                    on.discard(m)
                    group.add(m)
                    if m == node:
                        break
                if len(group) > 1:
                    out.append(frozenset(group))
    return out


def _path(graph, start, goal, within):
    """The shortest import path ``start -> ... -> goal`` inside ``within``."""
    prev, todo = {start: None}, [start]
    while todo:
        node = todo.pop(0)
        for nxt in sorted(graph[node]):
            if nxt in within and nxt not in prev:
                prev[nxt] = node
                if nxt == goal:
                    todo = []
                    break
                todo.append(nxt)
    path, node = [goal], goal
    while prev.get(node) is not None:
        node = prev[node]
        path.append(node)
    return path[::-1]


def _import_at(sources, graph, a, b):
    return f"`{a}` imports `{b}` ({sources[a][0]}:{graph[a][b]})"


def _closing(sources, graph, group, m):
    """The cycle through ``m`` in ``group`` and the import that closes it."""
    back = next(a for a in sorted(group) if m in graph[a])
    loop = _path(graph, m, back, group)
    return (" -> ".join([*loop, m]) + "; the import that closes it: "
            + _import_at(sources, graph, back, m))


def check_cycles(sources, graph, known):
    """What is wrong with the cycles of ``graph`` against the ``known``
    groups (a list of sets of modules)."""
    problems = []
    found = cycles(graph)
    for group in found:
        listed = [k for k in known if k & group]
        if not listed:
            m = min(group)
            problems.append(
                "a new import cycle: " + _closing(sources, graph, group, m)
                + ". Move the import or the code it needs so that no module "
                  "imports back; the cycles of ARCHITECTURE.md only shrink.")
            continue
        if len(listed) > 1:
            a, b = (min(k & group) for k in listed[:2])
            problems.append(
                f"two listed cycles became one: {' -> '.join(_path(graph, a, b, group))}"
                f" and back {' -> '.join(_path(graph, b, a, group))}. "
                "Remove the import that joins them.")
        for m in sorted(group - set().union(*listed)):
            problems.append(
                f"`{m}` joined an import cycle: "
                + _closing(sources, graph, group, m)
                + ". Remove that import; the cycles of ARCHITECTURE.md only "
                  "shrink.")
    for k in known:
        best = max(found, key=lambda g: len(g & k), default=frozenset())
        for m in sorted(k - best):
            problems.append(
                f"`{m}` is listed in a cycle of ARCHITECTURE.md but is no "
                "longer in it: take it out of the `cycles` block in this "
                "pull request.")
    return problems


def _matches(mod, pattern):
    return mod == pattern or mod.startswith(pattern + ".")


def check_layers(sources, graph, rules):
    """The imports that break ``rules`` (``(sources, targets, allowed)``,
    each a tuple of module prefixes)."""
    problems = []
    for froms, tos, allowed in rules:
        for a in sorted(graph):
            if not any(_matches(a, f) for f in froms):
                continue
            if any(_matches(a, x) for x in allowed):
                continue
            for b in sorted(graph[a]):
                if any(_matches(b, t) for t in tos) and not any(
                        _matches(a, t) for t in tos):
                    problems.append(
                        _import_at(sources, graph, a, b)
                        + f", but ARCHITECTURE.md says {', '.join(froms)} "
                          f"must not import {', '.join(tos)}. Move the code "
                          "the import needs to the lower layer, or change "
                          "the rule in ARCHITECTURE.md in the same pull "
                          "request.")
    return problems


# ----------------------------------------------------------- the document --

def _dotted(token):
    return token.rstrip("/").replace("/", ".")


def doc_blocks(text):
    """``{info string: body}`` of the fenced blocks of ``text``."""
    return dict(re.findall(r"^```(\w+)\n(.*?)^```", text, re.M | re.S))


def layer_rules(block):
    """``[(sources, targets, allowed)]`` from the ``layers`` block: lines
    ``A, B must not import C, D`` with an optional ``(except E, F)``."""
    rules = []
    for line in block.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.fullmatch(r"(.+?) must not import (.+?)(?: \(except (.+)\))?",
                         line)
        assert m, f"ARCHITECTURE.md: a layer rule I cannot read: {line!r}"

        def names(s):
            return tuple(_dotted(n.strip()) for n in s.split(","))
        rules.append((names(m[1]), names(m[2]),
                      names(m[3]) if m[3] else ()))
    return rules


def cycle_groups(block):
    """The groups of the ``cycles`` block, one per paragraph."""
    return [set(p.split()) for p in re.split(r"\n\s*\n", block) if p.split()]


def doc_names(text):
    """The checked names of ``text``: those in backticks and every module
    of its ``layers`` and ``cycles`` blocks."""
    names = set()
    for token in re.findall(r"`([^`\n]+)`", text):
        if _DOTTED.fullmatch(token) or _PATH.fullmatch(token):
            names.add(token)
    blocks = doc_blocks(text)
    for rule in layer_rules(blocks.get("layers", "")):
        names.update(n for part in rule for n in part)
    for group in cycle_groups(blocks.get("cycles", "")):
        names.update(group)
    return names


def _attributes(body):
    out = {}
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            out[node.name] = node
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(
                node.target, ast.Name):
            out[node.target.id] = node
    return out


def _has(text, chain):
    body = ast.parse(text).body
    for name in chain:
        node = _attributes(body).get(name)
        if node is None:
            return False
        body = getattr(node, "body", [])
    return True


def missing_names(names, sources, root):
    """The names of ``names`` that the code does not have."""
    missing = []
    for name in sorted(names):
        if "/" in name or "::" in name:
            path, _, func = name.partition("::")
            file = root / path.rstrip("/")
            ok = file.exists() and (path.endswith("/") == file.is_dir())
            if ok and func:
                ok = _has(file.read_text(encoding="utf-8"), [func])
        else:
            mod = _known(name, sources)
            rest = name[len(mod) + 1:].split(".") if mod and mod != name \
                else []
            ok = mod is not None and (not rest or _has(sources[mod][1], rest))
        if not ok:
            missing.append(name)
    return missing


def uncovered(names, sources, groups):
    """The modules of :data:`COVERED` the document has no place for."""
    named = {_dotted(n.partition("::")[0]).removesuffix(".py")
             for n in names}
    folders = {n for n in named if n in sources and sources[n][2]
               and n not in TOO_WIDE}
    grouped = set().union(*groups) if groups else set()
    out = []
    for mod in sorted(sources):
        if not any(_matches(mod, c) for c in COVERED) or mod in TOO_WIDE:
            continue
        if mod in grouped or any(_matches(n, mod) for n in named):
            continue
        if mod.rpartition(".")[0] in folders:
            continue
        out.append(mod)
    return out


# ---------------------------------------------------------- the real code --

@pytest.fixture(scope="module")
def real():
    sources = module_sources(ROOT)
    text = DOC.read_text(encoding="utf-8")
    return sources, import_graph(sources), text, doc_blocks(text)


def test_every_name_the_document_gives_exists(real):
    sources, _graph, text, _blocks = real
    missing = missing_names(doc_names(text), sources, ROOT)
    assert not missing, (f"ARCHITECTURE.md names what the code does not have:"
                         f" {missing}. {WHAT_TO_DO}")


def test_the_layer_rules_hold(real):
    sources, graph, _text, blocks = real
    rules = layer_rules(blocks["layers"])
    assert rules, "ARCHITECTURE.md has no `layers` block"
    problems = check_layers(sources, graph, rules)
    assert not problems, "\n".join(problems)


def test_the_import_cycles_are_the_known_ones(real):
    sources, graph, _text, blocks = real
    problems = check_cycles(sources, graph, cycle_groups(blocks["cycles"]))
    assert not problems, "\n".join(problems)


def test_every_module_has_a_place_in_the_document(real):
    sources, _graph, text, blocks = real
    left = uncovered(doc_names(text), sources, cycle_groups(blocks["cycles"]))
    assert not left, (f"ARCHITECTURE.md has no place for {left}: name each in "
                      "the section of the modules in the same pull request.")


def test_contributing_links_the_document():
    text = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "ARCHITECTURE.md" in text


# ------------------------------------------------- the checks, on made-up --

def _made_up(files):
    """:func:`module_sources` of ``{module: source}``; a name ending in
    ``/`` is a package."""
    out = {}
    for name, text in files.items():
        is_pkg = name.endswith("/")
        mod = name.rstrip("/")
        out[mod] = (mod.replace(".", "/") + ".py", text, is_pkg)
    return out


def test_imports_in_functions_count_and_type_checking_does_not():
    sources = _made_up({
        "sw2robot/": "",
        "sw2robot.base": "def f():\n    from . import arm\n",
        "sw2robot.arm": ("from typing import TYPE_CHECKING\n"
                         "if TYPE_CHECKING:\n    from .plate import P\n"),
        "sw2robot.plate": "import sw2robot.base\n"})
    graph = import_graph(sources)
    assert graph["sw2robot.base"] == {"sw2robot.arm": 2}
    assert graph["sw2robot.arm"] == {}
    assert graph["sw2robot.plate"] == {"sw2robot.base": 1}


def test_the_check_sees_a_new_cycle_and_names_the_closing_import():
    sources = _made_up({"sw2robot/": "",
                        "sw2robot.base": "from . import arm\n",
                        "sw2robot.arm": "x = 1\nfrom . import base\n"})
    graph = import_graph(sources)
    problems = check_cycles(sources, graph, [])
    assert len(problems) == 1
    assert "new import cycle" in problems[0]
    assert "sw2robot.arm -> sw2robot.base -> sw2robot.arm" in problems[0]
    assert "closes it: `sw2robot.base` imports `sw2robot.arm` " \
        "(sw2robot/base.py:1)" in problems[0]


def test_the_check_sees_a_module_joining_a_known_cycle():
    sources = _made_up({"sw2robot/": "",
                        "sw2robot.base": "from . import arm\n",
                        "sw2robot.arm": "from . import base, plate\n",
                        "sw2robot.plate": "from . import arm\n"})
    graph = import_graph(sources)
    known = [{"sw2robot.base", "sw2robot.arm"}]
    problems = check_cycles(sources, graph, known)
    assert len(problems) == 1
    assert problems[0].startswith("`sw2robot.plate` joined")
    assert "`sw2robot.arm` imports `sw2robot.plate`" in problems[0]


def test_the_check_sees_a_listed_module_that_left_its_cycle():
    sources = _made_up({"sw2robot/": "",
                        "sw2robot.base": "from . import arm\n",
                        "sw2robot.arm": "from . import base\n",
                        "sw2robot.plate": ""})
    graph = import_graph(sources)
    known = [{"sw2robot.base", "sw2robot.arm", "sw2robot.plate"}]
    problems = check_cycles(sources, graph, known)
    assert len(problems) == 1
    assert "`sw2robot.plate` is listed" in problems[0]
    assert check_cycles(sources, graph,
                        [{"sw2robot.base", "sw2robot.arm"}]) == []


def test_the_check_sees_a_broken_layer_rule():
    sources = _made_up({"sw2robot/": "", "sw2robot.low/": "",
                        "sw2robot.low.base": "from sw2robot.high import arm\n",
                        "sw2robot.high/": "",
                        "sw2robot.high.arm": "from sw2robot.low import base\n",
                        "sw2robot.high.plate": ""})
    graph = import_graph(sources)
    rules = layer_rules("sw2robot/low/ must not import sw2robot/high/\n")
    problems = check_layers(sources, graph, rules)
    assert len(problems) == 1
    assert "`sw2robot.low.base` imports `sw2robot.high.arm`" in problems[0]
    allowed = layer_rules("sw2robot/low/ must not import sw2robot/high/ "
                          "(except sw2robot.low.base)\n")
    assert check_layers(sources, graph, allowed) == []


def test_the_check_sees_a_name_the_code_does_not_have(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_arm.py").write_text(
        "def test_plate():\n    pass\n", encoding="utf-8")
    sources = _made_up({"sw2robot/": "",
                        "sw2robot.arm": "class Arm:\n    def move(self):\n"
                                        "        pass\nBASE = 1\n"})
    text = ("`sw2robot.arm` `sw2robot.arm.Arm.move` `sw2robot.arm.BASE` "
            "`tests/test_arm.py::test_plate` `sw2robot.arm.plate` "
            "`sw2robot.plate` `tests/test_base.py` "
            "`tests/test_arm.py::test_base` `joints.yaml`")
    assert missing_names(doc_names(text), sources, tmp_path) == [
        "sw2robot.arm.plate", "sw2robot.plate", "tests/test_arm.py::test_base",
        "tests/test_base.py"]


def test_the_check_sees_a_module_without_a_place():
    sources = _made_up({"sw2robot/": "", "sw2robot.exporter/": "",
                        "sw2robot.exporter.base": "",
                        "sw2robot.exporter.arm": "",
                        "sw2robot.exporter.parts/": "",
                        "sw2robot.exporter.parts.plate": "",
                        "sw2robot.editor/": "",
                        "sw2robot.editor.view": ""})
    names = {"sw2robot.exporter.base.build", "sw2robot/exporter/parts/"}
    assert uncovered(names, sources, [{"sw2robot.exporter.arm"}]) == [
        "sw2robot.editor.view"]
    # a folder of a whole layer places nothing
    assert uncovered({"sw2robot/exporter/", "sw2robot/editor/"}, sources,
                     []) == ["sw2robot.editor.view", "sw2robot.exporter.arm",
                             "sw2robot.exporter.base",
                             "sw2robot.exporter.parts",
                             "sw2robot.exporter.parts.plate"]
