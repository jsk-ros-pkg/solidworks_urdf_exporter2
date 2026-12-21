"""Menu choices whose value is an English keyword are translated.

The sub-assembly mode and joint-type menus and the "auto" choice of the
sub-assembly menus show, in every language but English, the
catalog's translation with the keyword in brackets (``web/i18n.js``
``tKeyword``).  A catalog entry that is still the bare English keyword would
show "auto (auto)", so every such key needs a real translation in each
language.  The tree mode menu keeps its translated labels without the
keyword.  The browser side is in tests/e2e/verify_option_labels.mjs.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "sw2robot" / "editor" / "web"

# catalog key -> the keyword it labels
KEYWORD_KEYS = {
    "subasm.overrideAuto": "auto",
    "subasm.overrideExpand": "expand",
    "subasm.overrideNoExpand": "no_expand",
    "subasm.parentAuto": "auto",
    "subasm.driverJointAuto": "auto",
    "subasm.cycleBreakAuto": "auto",
    "ui.btFixed": "fixed",
    "ui.btRevolute": "revolute",
    "ui.btContinuous": "continuous",
    "ui.btPrismatic": "prismatic",
    "ui.btPlanar": "planar",
    "ui.btFloating": "floating",
    "ui.btMassOnly": "mass-only",
}

_PROBE = r"""
const fs = require('fs');
const vm = require('vm');
const [web, keys, ...codes] = process.argv.slice(1);
const src = fs.readFileSync(`${web}/i18n.js`, 'utf8');
const start = src.indexOf('const I18N = {');
const end = src.indexOf('\n  };', start);
const base = vm.runInNewContext(`(${src.slice(start + 'const I18N = '.length, end + 4)})`);
const out = {};
for (const k of JSON.parse(keys)) {
  out[k] = { en: base[k]?.en, ja: base[k]?.ja };
}
for (const code of codes) {
  const ctx = { window: {} };
  vm.runInNewContext(fs.readFileSync(`${web}/i18n.${code}.js`, 'utf8'), ctx);
  const table = ctx.window.SW2_I18N[code];
  for (const k of Object.keys(out)) { out[k][code] = table[k]; }
}
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def labels():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    src = (WEB / "i18n.js").read_text(encoding="utf-8")
    block = src[src.index("const LANGS = ["):]
    codes = [c for c in re.findall(r"code: '([^']+)'", block[:block.index("];")])
             if c not in ("en", "ja")]
    res = subprocess.run(
        [node, "-e", _PROBE, str(WEB), json.dumps(list(KEYWORD_KEYS)), *codes],
        capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(res.stdout)


@pytest.mark.parametrize("key", list(KEYWORD_KEYS))
def test_english_is_the_keyword(labels, key):
    assert labels[key]["en"] == KEYWORD_KEYS[key]


@pytest.mark.parametrize("key", list(KEYWORD_KEYS))
def test_every_other_language_translates_the_keyword(labels, key):
    bare = {lang: v for lang, v in labels[key].items()
            if lang != "en" and (not v or v == KEYWORD_KEYS[key])}
    assert bare == {}, f"{key} is not translated"


def test_one_helper_labels_every_keyword_menu():
    js = {p.name: p.read_text(encoding="utf-8") for p in WEB.glob("*.js")}
    # the old untranslated joint-type label and the bare auto / mode labels
    assert "'mass_only' ? 'mass-only' : t)" not in js["selection.js"]
    for name, key in [("subassembly-choices.js", "subasm.parentAuto"),
                      ("subassembly-choices.js", "subasm.driverJointAuto"),
                      ("subassembly-preview.js", "subasm.cycleBreakAuto"),
                      ("subassembly-preview.js", "subasm.overrideAuto")]:
        assert f"tKeyword('{key}'" in js[name], f"{name} labels {key} plainly"


def test_tree_mode_menu_keeps_its_labels():
    # already translated ("全展開"); the keyword in brackets would squeeze the
    # filter field beside it on the same line
    js = (WEB / "tree.js").read_text(encoding="utf-8")
    assert "t('tree.modeExpanded')" in js
    assert "t('tree.modeSubassembly')" in js
    assert "tKeyword('tree.mode" not in js
