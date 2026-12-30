"""What the editor page shows after an edit is what a fresh load shows.

Each thing the page draws is decided in one place of ``editor/web``, and the
paths that edit, load or rebuild ask that place instead of deciding again:

* the root row's component label: ``rootCompLabel`` in ``tree.js`` (the tree
  and the root pose box used to disagree on which root row gets it);
* a link's colour: ``packageState.linkColors``, written by
  ``rememberLinkColor`` (or taken whole from the server's component data)
  and shown by ``showLinkColor`` (a reset or a colour that reaches several
  links used to leave a painted colour on the page);
* the TF view's dimming: ``dimMaterial`` in ``frames.js``, over every
  material a mesh can wear (only the shown one was dimmed, so a mesh whose
  hover tint went after a rebuild was drawn solid);

The browser side of each is replayed by ``tests/e2e/repros``; these tests
fail when a second copy of a rule comes back.
"""

import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "sw2robot" / "editor" / "web"


def _sources():
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(WEB.glob("*.js"))
            if not p.name.startswith("i18n")}


def _function_bodies(src):
    """``{name: body}`` of the top-level ``function``s of a JS module."""
    out, starts = {}, list(re.finditer(
        r"^(?:export )?(?:async )?function (\w+)\(", src, re.M))
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(src)
        out[m.group(1)] = src[m.start():end]
    return out


def _where(pattern):
    """``[(file, function)]`` of every top-level function matching ``pattern``."""
    hits = []
    for name, src in _sources().items():
        for fn, body in _function_bodies(src).items():
            if re.search(pattern, body):
                hits.append((name, fn))
    return sorted(hits)


def test_root_label_is_decided_in_one_place():
    # the root's component (rootBaseName) is turned into a label only by
    # rootCompLabel; the tree and the root pose box both ask it
    assert _where(r"rootBaseName\s*\?") == [("tree.js", "rootCompLabel")]
    assert _where(r"\.rootcomp[^\n]*textContent|rc\.textContent") == [
        ("tree.js", "refreshRootCompLabels")]
    assert re.search(r"rootCompLabel\(rootName\)", _sources()["tree.js"])


def test_link_colours_are_written_in_one_place():
    # one link's override is written only by rememberLinkColor; the whole
    # map is taken from the server's component data only
    one = r"linkColors\[[^\]]+\]\s*=(?!=)|delete\s+packageState\.linkColors\["
    assert _where(one) == [("link-look.js", "rememberLinkColor")]
    assert _where(r"packageState\.linkColors\s*=(?!=)") == [
        ("capture-progress.js", "refreshCompMeta")]


def test_link_colours_are_shown_from_the_one_record():
    bodies = _function_bodies(_sources()["link-look.js"])
    # every link is shown, so a link whose override went loses its paint
    assert "showLinkColor(name)" in bodies["applyPersistedColors"]
    assert "Object.keys(viewer.robot.links)" in bodies["applyPersistedColors"]
    # the editors show what they recorded, and take the server's colours
    for fn in ("setLinkColor",):
        assert "applyLinkColor(" not in bodies[fn]
        assert "resetLinkColor(" not in bodies[fn]
        assert "refreshCompMeta()" in bodies[fn]
    batch = _sources()["batch-look.js"]
    assert "applyLinkColor(" not in batch and "resetLinkColor(" not in batch
    assert batch.count("refreshCompMeta()") >= 2


def test_tf_dimming_is_done_in_one_place():
    # the dimmed opacity is set by dimMaterial only, and setTF dims every
    # material a mesh can wear, not only the one it shows
    assert _where(r"\.opacity\s*=\s*TF_DIM_OPACITY") == [("frames.js", "dimMaterial")]
    assert _where(r"dimmedMats\.set\(") == [("frames.js", "_tintedClone"),
                                            ("frames.js", "dimMaterial")]
    bodies = _function_bodies(_sources()["frames.js"])
    assert "meshMaterials(c)" in bodies["setTF"]
    for kept in ("savedMats.get(c)", "c.__origMaterial", "tintClones.get("):
        assert kept in bodies["meshMaterials"]


