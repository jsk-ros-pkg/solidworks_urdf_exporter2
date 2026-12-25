"""The editor page sends every edit of the package through one line.

Two edits sent close together used to be answered in any order, and each
handler updated the view on its own: a root pose answered after a re-root's
reload was applied to a robot it was not made for.  Now ``queueEdit`` in
``edit-queue.js`` is the one place an edit request leaves the page, and the
next one waits until the previous one is answered and shown.

The server already decides which requests change the package
(``POST_CHANGES``); this test makes the page ask it, so a new handler that
sends an edit on its own fails here.
"""
import re
from pathlib import Path

from sw2robot.editor.webserver import POST_CHANGES

WEB = Path(__file__).resolve().parents[1] / "sw2robot" / "editor" / "web"

# fetch('<url>' ...  or  fetch(`<url>...  or  fetch('/api/' + x
_FETCH = re.compile(r"\bfetch\(\s*(['`])(/api/[^'`?$]*)")


def _edit_fetches(text):
    for m in _FETCH.finditer(text):
        url = m.group(2)
        if url in POST_CHANGES or url == "/api/":
            yield text[:m.start()].count("\n") + 1, url


def test_no_module_sends_an_edit_outside_the_queue():
    found = []
    for path in sorted(WEB.glob("*.js")):
        if path.name == "edit-queue.js":
            continue
        text = path.read_text(encoding="utf-8")
        found += [f"{path.name}:{line} {url}" for line, url in _edit_fetches(text)]
    assert found == []


def test_the_queue_alone_sends_requests_and_hands_them_to_tasks():
    src = (WEB / "edit-queue.js").read_text(encoding="utf-8")
    # `post` is not exported: a task gets it from queueEdit
    assert not re.search(r"export\s+(async\s+)?function\s+post\b", src)
    assert re.search(r"task\(post\)", src)
    # one chain, extended in one place
    assert len(re.findall(r"\btail\s*=(?!=)", src)) == 2   # declaration + queueEdit


def test_no_second_chain_of_edits():
    # the type saves and the collision saves had their own chains
    for path in sorted(WEB.glob("*.js")):
        if path.name == "edit-queue.js":
            continue
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\b\w+(Chain|chain)\s*=\s*\w+(Chain|chain)\s*\.then\(", text), path.name
        assert "typePersistChain" not in text, path.name


def test_the_check_sees_an_edit_sent_on_its_own():
    text = ("async function f() {\n"
            "  await fetch('/api/set_base', { method: 'POST' });\n"
            "  await fetch('/api/' + which, { method: 'POST' });\n"
            "  await fetch('/api/root_pose');\n}\n")
    assert list(_edit_fetches(text)) == [(2, "/api/set_base"), (3, "/api/")]
