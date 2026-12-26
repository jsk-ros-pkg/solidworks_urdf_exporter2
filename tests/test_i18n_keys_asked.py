"""Every i18n key the page asks for exists in every language.

A key i18n.js lacks is shown as the key itself (``t`` falls back to it), in
every language, and nothing fails.  This collects the keys named in
index.html (``data-i18n``, ``data-i18n-*``) and in the scripts
(``t('...')`` with a constant text, and keys built from parts by the list of
values the code builds them from) and checks each against the English
catalogue of i18n.js and every language file.  A ``t(...)`` whose key is
built from parts not listed in ``_BUILT`` fails too: add its list there.
"""
import re
from pathlib import Path

import pytest

from sw2robot.exporter import collision as C

WEB = Path(__file__).resolve().parents[1] / "sw2robot" / "editor" / "web"


def _read(name):
    return (WEB / name).read_text(encoding="utf-8")


def _js_list(name, const):
    """The strings of ``const NAME = [...]`` in the script ``name``."""
    m = re.search(rf"const {const} = \[([^\]]*)\]", _read(name))
    assert m, f"{name}: no list {const}"
    return re.findall(r"'([^']+)'", m.group(1))


def _js_map_values(name, const):
    """The string values of ``const NAME = {...}`` in the script ``name``."""
    m = re.search(rf"const {const} = \{{([^}}]*)\}}", _read(name))
    assert m, f"{name}: no map {const}"
    return re.findall(r":\s*'([^']+)'", m.group(1))


#: The keys built from parts: (script, the key's text as written) -> keys.
#: ``coll.${mode}word`` in coacd-preview.js is not here: collModeWord asks
#: for it only to see whether it exists, and shows the mode when it does not.
_OPTIONAL = {("coacd-preview.js", "key")}

#: The keys built from parts: (script, the key's text as written) -> keys.
_BUILT = {
    ("collision-edit.js", "`coll.gizmo.${m}`"):
        [f"coll.gizmo.{m}" for m in re.findall(
            r"modeBtn\('([^']+)'\)", _read("collision-edit.js"))],
    ("collision-edit.js", "`coll.mode.${m}`"):
        [f"coll.mode.{m}" for m in C.MODES],
    ("collision-edit.js", "`coll.combine.${c}`"):
        [f"coll.combine.{c}" for c in C.COMBINES],
    **{("mass-heatmap.js", f"`heat.{part}.${{{v}}}{end}`"):
       [f"heat.{part}.{m}{end}"
        for m in _js_list("mass-heatmap.js", "HEAT_METRICS")]
       for part, v, end in [("none", "heatMetric", ""),
                            ("none", "metric", ""),
                            ("m", "m", ".t"), ("m", "m", ""),
                            ("top", "metric", ""),
                            ("legend", "metric", "")]},
    ("capture-progress.js", "k"):
        _js_map_values("capture-progress.js", "PROG_STAGE_KEY"),
    ("selection.js", "TYPE_KEYS[ty]"):
        _js_map_values("selection.js", "TYPE_KEYS"),
    ("link-info.js", "okKey"):
        re.findall(r"\}, '([\w.]+)'\)\)", _read("link-info.js")),
    ("tree.js", "'drive.' + d"):
        [f"drive.{d}" for d in _js_list("tree.js", "DRIVE_ORDER")],
    ("tree.js", "'drive.' + d + 'Help'"):
        [f"drive.{d}Help" for d in _js_list("tree.js", "DRIVE_ORDER")],
}

_CONST = re.compile(r"""^(['"])([\w.\-]+)\1$""")
_CHOICE = re.compile(r"""^[^?]+\?\s*'([\w.\-]+)'\s*:\s*'([\w.\-]+)'$""")


def _asked():
    """{key: [where it is asked]} of every key the page asks for."""
    asked = {}
    html = _read("index.html")
    for k in re.findall(r"""\bdata-i18n(?:-[\w-]+)?=["']([^"']+)["']""",
                        html):
        asked.setdefault(k, []).append("index.html")
    for path in sorted(WEB.glob("*.js")):
        if path.name.startswith("i18n"):
            continue
        src = path.read_text(encoding="utf-8")
        for k in re.findall(r"""data-i18n(?:-[\w-]+)?=\\?["']([\w.\-]+)""",
                            src):
            asked.setdefault(k, []).append(path.name)
        # the first argument of t(...): up to the first ',' or ')' outside
        # a template's ${...}
        for m in re.finditer(r"(?<![\w.$])t\(\s*", src):
            arg, depth, i = "", 0, m.end()
            while i < len(src):
                c = src[i]
                if src.startswith("${", i):
                    depth += 1
                elif c == "}" and depth:
                    depth -= 1
                elif c in ",)" and not depth:
                    break
                arg += c
                i += 1
            arg = arg.strip()
            const, choice = _CONST.match(arg), _CHOICE.match(arg)
            if const:
                keys = [const.group(2)]
            elif choice:
                keys = list(choice.groups())
            elif (path.name, arg) in _OPTIONAL:
                keys = []
            else:
                built = _BUILT.get((path.name, arg))
                assert built, (f"{path.name}: the key {arg} is built from "
                               f"parts; list its values in _BUILT")
                keys = built
            for k in keys:
                asked.setdefault(k, []).append(path.name)
    return asked


def _english():
    src = _read("i18n.js")
    start = src.index("const I18N = {")
    block = src[start:src.index("\n  };", start)]
    return set(re.findall(r"^\s*'([\w.\-]+)':\s*\{", block, re.M))


def _langs():
    src = _read("i18n.js")
    block = src[src.index("const LANGS = ["):]
    block = block[:block.index("];")]
    return [c for c in re.findall(r"code: '([^']+)'", block)
            if c not in ("en", "ja")]


def _lang_keys(code):
    return set(re.findall(r"^\s*'([\w.\-]+)':", _read(f"i18n.{code}.js"),
                          re.M))


def test_keys_are_found():
    asked = _asked()
    # the collector reads both kinds of place and the built keys
    assert "ui.btFixed" in asked and "coll.mode.hull" in asked
    assert "heat.m.mass.t" in asked and "drive.motorHelp" in asked
    assert "li.mirrorOk" in asked and "prog.s.zip" in asked
    assert "merge.on" in asked and "merge.off" in asked


def test_every_asked_key_is_in_i18n_js():
    en = _english()
    missing = {k: w for k, w in _asked().items() if k not in en}
    assert missing == {}


@pytest.mark.parametrize("code", _langs())
def test_every_asked_key_is_in_each_language(code):
    have = _lang_keys(code)
    missing = {k: w for k, w in _asked().items() if k not in have}
    assert missing == {}
