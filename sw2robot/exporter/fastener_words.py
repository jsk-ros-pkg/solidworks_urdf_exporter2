"""The fastener word lists of ``data/fastener_words.json`` and the regexes
built from them.

This module sits in ``sw2robot.exporter``, the package that holds ``data/``,
so ``_load_word_patterns`` reads the file from its own package.
"""

from __future__ import annotations

import importlib.resources
import json
import re

# Standard-hardware nomenclature, matched (case-insensitively) against BOTH a
# part's containing library FOLDER and its own name.  A bolt threaded into a
# tapped hole shows up as a concentric mate, which the joint classifier would
# otherwise read as a hinge -- so every screw/nut/washer/pin spawns a spurious
# revolute (and, mate-less mirror copies inherit one from a twin).  CAD does not
# expose a clean "I am a fastener" flag here (these are an in-house purchased-
# parts library, not SolidWorks Toolbox, and the threads are modelled geometry,
# not cosmetic-thread features), so we key off the catalogue naming that the
# library does carry.  The words, per language (EN, TR, Chinese, JP), live in
# data/fastener_words.json; the size pattern (M3x6, FS-M3) is the unambiguous
# fastener tell.
# 'screw'/'pin' are bounded so they fire on the hardware noun but NOT on
# compound part names that merely contain them -- NejiNeji's "screwlock" /
# "ScrewRing" connectors and "Pinion" gears are structural, not fasteners.
# 'washer' is not bounded on the left ("lockwasher", "springwasher" are
# hardware) but skips "dishwasher": an appliance whose door and racks move.
# 'pin' is a part, not a pin COUNT ("40 pin", "2-pin") or an electrical pin
# header / connector / socket.  'vida' is Turkish for screw.
_FASTENER_WORDS_FILE = "fastener_words.json"
# the context a word entry may ask for just before / just after it
_WORD_BEFORE = {
    "letter": r"(?<![a-z])",
    "alnum": r"(?<![a-z0-9])",
    "count": r"(?<![a-z0-9])(?<![0-9][\s_-])",
    "digit": r"(?<!\d)",
    "separator": r"[\s_-]",
}
_WORD_AFTER = {
    "letter": r"(?![a-z])",
    "word": r"\b",
}
# a space inside a word stands for any run of separators
_WORD_GAP = r"[\s_-]*"


def _word_text(word):
    """The regex for one word, a space in it matching any run of separators."""
    return _WORD_GAP.join(re.escape(part) for part in word.split(" "))


def _word_pattern(entry):
    """The regex for one entry of ``data/fastener_words.json``.

    Parameters
    ----------
    entry : str or dict
        A bare word, matched anywhere, or a dict with ``word`` and the
        optional ``before`` / ``after`` (keys of ``_WORD_BEFORE`` /
        ``_WORD_AFTER``) and ``not_preceded_by`` / ``not_followed_by`` (lists
        of words that veto the match there).

    Returns
    -------
    str
        The regex, without flags.
    """
    if isinstance(entry, str):
        return _word_text(entry)
    unknown = set(entry) - {"word", "before", "after",
                            "not_preceded_by", "not_followed_by"}
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)} in word entry {entry}")
    parts = []
    if "before" in entry:
        parts.append(_WORD_BEFORE[entry["before"]])
    parts += [f"(?<!{_word_text(w)})" for w in entry.get("not_preceded_by", ())]
    parts.append(_word_text(entry["word"]))
    if "after" in entry:
        parts.append(_WORD_AFTER[entry["after"]])
    vetoes = entry.get("not_followed_by", ())
    if vetoes:
        parts.append("(?!" + "|".join(_word_text(w) for w in vetoes) + ")")
    return "".join(parts)


def _load_word_patterns(path=None):
    """Compile the per-language word lists of ``data/fastener_words.json``.

    Parameters
    ----------
    path : str or None
        The JSON file; None reads the one shipped in the package.

    Returns
    -------
    dict of str to re.Pattern
        One case-insensitive pattern per list ("fastener", "motion_screw"),
        matching any word of any language in it.
    """
    if path is None:
        text = (importlib.resources.files(__package__) / "data"
                / _FASTENER_WORDS_FILE).read_text(encoding="utf-8")
    else:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    data = json.loads(text)
    return {
        kind: re.compile(
            "|".join(_word_pattern(e) for words in by_lang.values()
                     for e in words),
            re.IGNORECASE)
        for kind, by_lang in data.items() if not kind.startswith("_")}
