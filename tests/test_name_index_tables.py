"""The name index answers from tables made once, and answers as the plain
search over every component does.

The components are made in code: a fixed ``base``, sub-assembly instances
``arm-1`` / ``arm-2`` expanded into their plates, a nested instance, a part
with a non-ASCII name (it answers to its old ASCII key), and parts whose
names repeat or begin with another's.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from sw2robot.exporter import name_index
from sw2robot.exporter.mate_relation import JointAxes, mate_relation
from sw2robot.exporter.model import legacy_link_aliases
from sw2robot.exporter.modelparts.tree import resolve_directed
from sw2robot.exporter.name_index import NameIndex, below, instance_link


def _comp(name, link, links=None, anchor_of=()):
    return SimpleNamespace(name=name, link_name=link,
                           instance_links=dict(links or {}),
                           frame_anchor_of=tuple(anchor_of),
                           is_fastener=False)


def _comps():
    arm1 = {"arm-1": "arm_1"}
    arm2 = {"arm-2": "arm_2"}
    nested = {"arm-2": "arm_2", "arm-2/wrist-1": "arm_2__wrist_1"}
    return [
        _comp("base", "base"),
        _comp("arm-1/plate-1", "arm_1__plate_1", arm1, ("arm-1",)),
        _comp("arm-1/plate-2", "arm_1__plate_2", arm1),
        _comp("arm-2/plate-1", "arm_2__plate_1", arm2, ("arm-2",)),
        _comp("arm-2/wrist-1/plate-1", "arm_2__wrist_1__plate_1", nested,
              ("arm-2/wrist-1",)),
        _comp("arm-2/wrist-1/plate-2", "arm_2__wrist_1__plate_2", nested),
        # a top-level part whose link name begins with an instance's
        _comp("clash-1", "arm_1__clash_1"),
        # a link name that is another part's name, and a repeated link name
        _comp("plate", "base"),
        _comp("台-1", "tai_1"),
        _comp("cover-1", "cover_1"),
        _comp("cover-10", "cover_10"),
        _comp("bracket-1", "bracket_1"),
    ]


# the plain searches over every component, as the index answered before it
# had tables


def _plain_exact(comps, ref):
    return next((c for c in comps if c.link_name == ref or c.name == ref),
                None)


def _plain_members(comps, ref):
    raw = str(ref)
    if any(c.link_name == raw or c.name == raw for c in comps):
        return []
    prefix = name_index._safe_name(raw) + "__"
    return [c.name for c in comps
            if below(c.name, raw) or instance_link(c, raw) is not None
            or ("/" in c.name and c.link_name.startswith(prefix))]


def _plain_candidates(comps, ref):
    raw = str(ref)
    safe = name_index._safe_name(raw)
    out = [c.name for c in comps
           if raw.startswith((c.name + "/",
                              name_index._safe_name(c.name) + "/",
                              c.link_name + "__"))
           or safe.startswith(c.link_name + "__")]
    if not out:
        out = [comp.name for old, comp in legacy_link_aliases(comps).items()
               if raw.startswith(old + "__")]
    return out


def _plain_holder(comps, path):
    hits = [c.name for c in comps
            if c.name == path or (c.name and path.startswith(c.name + "/"))]
    return max(hits, key=len) if hits else None


def _plain_base(comps, hint):
    h = hint.lower()
    for c in comps:
        if h == c.name.lower() or h == c.link_name.lower():
            return c
    return None


def _refs(comps):
    refs = set()
    for c in comps:
        refs.update((c.name, c.link_name))
        refs.update(c.instance_links)
        refs.update(c.instance_links.values())
    refs.update(("arm-2/wrist-1", "arm_2__wrist_1", "c_1",
                 "arm-1/plate-1/screw-1", "arm_1__plate_1__screw_1",
                 "c_1__screw_1", "nothing", "", "plate", "cover-1",
                 "COVER-1", "BASE", "ARM_1__PLATE_2", "arm", "wrist",
                 "bracket-1/plate-1", "bracket_1__plate_1"))
    return sorted(refs)


@pytest.mark.parametrize("ref", _refs(_comps()))
def test_each_table_answer_is_the_plain_search(ref):
    comps = _comps()
    index = NameIndex(comps)
    assert index.exact(ref) is _plain_exact(comps, ref)
    assert index.expanded_members(ref) == _plain_members(comps, ref)
    assert index.collapsed_candidates(ref) == _plain_candidates(comps, ref)
    assert index.holder(ref) == _plain_holder(comps, ref)
    found = index.base(ref) if ref else None
    if _plain_base(comps, ref) is not None:
        assert found is _plain_base(comps, ref)
    plain_part = _plain_exact(comps, ref)
    if plain_part is not None:
        assert index.match_part(ref) == plain_part.name


def test_old_keys_and_substrings_still_resolve():
    index = NameIndex(_comps())
    assert legacy_link_aliases(index.components)["c_1"].name == "台-1"
    assert index.match_part("c_1") == "台-1"
    # only a name nothing else matches falls to the substring rule, and
    # takes the first component in build order
    assert index.match_part("plate-2") == "arm-1/plate-2"
    assert index.match_part("wrist_1__plate") == "arm-2/wrist-1/plate-1"
    assert index.match_part("nothing") is None


def test_repeated_names_answer_with_the_first_component():
    index = NameIndex(_comps())
    # "base" is the link name of two components and the name of one
    assert index.exact("base").name == "base"
    assert index.pair_end("base") == "plate"


def test_the_components_cannot_change_under_an_index():
    comps = _comps()
    index = NameIndex(comps)
    assert index.exact("cover-1") is not None
    comps.clear()
    assert isinstance(index.components, tuple)
    assert index.exact("cover-1") is not None
    with pytest.raises(AttributeError):
        index.components.append(_comp("lid-1", "lid_1"))


def _robot(n_units, n_parts):
    comps = [_comp("base", "base")]
    rows = []
    for u in range(n_units):
        inst = f"unit{u}-1"
        links = {inst: f"unit{u}_1"}
        for k in range(n_parts):
            comps.append(_comp(f"{inst}/arm{k}-1", f"unit{u}_1__arm{k}_1",
                               links))
            if k:
                rows.append({"parent": f"{inst}/arm{k - 1}-1",
                             "child": f"unit{u}_1__arm{k}_1",
                             "type": "revolute"})
        rows.append({"parent": "base", "child": f"{inst}/arm0-1"})
    return comps, rows


def _count_lookup_steps(monkeypatch, n_units):
    """How many times the lookups of one pass over the rows name a
    component's name, or make a link-name form."""
    counts = {"safe": 0, "below": 0}
    real_safe, real_below = name_index._safe_name, name_index.below

    def safe(raw):
        counts["safe"] += 1
        return real_safe(raw)

    def below_(name, path):
        counts["below"] += 1
        return real_below(name, path)

    monkeypatch.setattr(name_index, "_safe_name", safe)
    monkeypatch.setattr(name_index, "below", below_)
    comps, rows = _robot(n_units, 10)
    directed = resolve_directed(comps, rows, adjacency={})
    index = NameIndex(comps)
    for u in range(n_units):
        assert len(index.expanded_members(f"unit{u}_1")) == 10
        assert index.collapsed_anchor(f"unit{u}-1/arm3-1/screw-1") \
            == f"unit{u}-1/arm3-1"
    monkeypatch.undo()
    assert len(directed) == len(rows)
    return counts["safe"] + counts["below"], len(rows)


def test_lookups_grow_with_the_rows_not_with_their_square(monkeypatch):
    small, rows_small = _count_lookup_steps(monkeypatch, 4)
    large, rows_large = _count_lookup_steps(monkeypatch, 16)
    growth = rows_large / rows_small            # four times the rows
    assert large <= small * growth * 1.5, (small, large)


def _plain_bearing(conc, axes, tol):
    for pt, d in axes:
        d = np.asarray(d, float) / np.linalg.norm(d)
        pt = np.asarray(pt, float)
        if all(abs(float(d @ e)) >= 0.999
               and np.linalg.norm((q - pt) - ((q - pt) @ d) * d) <= tol
               for q, e in conc):
            return True
    return False


def test_the_bearing_test_on_all_axes_at_once_is_the_loop_over_them():
    rng = np.random.default_rng(7)
    z = np.array([0.0, 0.0, 1.0])
    axes = [(rng.normal(size=3) * 0.1, z if k % 3 else rng.normal(size=3))
            for k in range(40)]
    tol = 1e-3
    for k in range(200):
        pt, d = axes[k % len(axes)]
        unit = np.asarray(d, float) / np.linalg.norm(d)
        lines = [(np.asarray(pt) + unit * 0.02, unit)]
        if k % 2:
            lines.append((np.asarray(pt) + rng.normal(size=3) * 10.0 ** -rng
                          .integers(2, 5), unit))
        if k % 5 == 0:
            lines.append((rng.normal(size=3), z))
        rec = {"mates": [{"type": "CONCENTRIC", "points": [list(q)],
                          "dirs": [list(e)]} for q, e in lines]}
        relation = mate_relation(rec)
        want = _plain_bearing(lines, axes, tol)
        assert relation.is_bearing_of(axes, tol) is want
        assert relation.is_bearing_of(JointAxes(axes), tol) is want
    assert mate_relation({"mates": [{"type": "CONCENTRIC", "points": [[0, 0, 0]],
                                     "dirs": [[0, 0, 1]]}]}
                         ).is_bearing_of([]) is False
