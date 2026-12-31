"""Traditional Chinese (zh-TW) is a display language of the web editor (#416).

The editor is served by ``sw2robot.editor.webserver`` and opened in headless
Chromium.  The tests check what a user sees, not the source text:

* the zh-TW table the page loads has every key of the English base catalogue,
  and no entry is empty;
* the language bar offers a ``zh-TW`` button labelled 繁體中文;
* with zh-TW selected, known strings render in Traditional Chinese with
  Taiwan terminology;
* a browser whose preferred language is zh-TW, zh-Hant or zh-HK starts in
  zh-TW, while zh-CN (and plain zh) still starts in Simplified Chinese.

The page needs no model and no network: the i18n scripts are classic scripts
that run before any module import.  The test needs a Chromium build
(CHROME_PATH, or Chrome/Edge/Chromium found on the machine) that starts
headless, and the ``websockets`` package; it is skipped when either is
missing, with the browser's own error in the skip reason.
"""

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import pytest


def _chromium():
    cands = [os.environ.get("CHROME_PATH")]
    for name in ("google-chrome", "google-chrome-stable", "chromium",
                 "chromium-browser", "chrome", "msedge"):
        cands.append(shutil.which(name))
    cands += [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for c in cands:
        if c and Path(c).is_file():
            return c
    return None


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class _Cdp:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def call(self, method, **params):
        self.n += 1
        await self.ws.send(json.dumps({"id": self.n, "method": method,
                                       "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]

    async def eval(self, expr):
        r = await self.call("Runtime.evaluate", expression=expr,
                            awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")


# English base keys, read from the I18N object literal in i18n.js the same way
# tests/test_i18n_catalog.py does in node; then the zh-TW table the page loaded.
_CATALOG_JS = r"""
(async () => {
  const src = await (await fetch('/i18n.js')).text();
  const start = src.indexOf('const I18N = {');
  const end = src.indexOf('\n  };', start);
  const base = (0, eval)(`(${src.slice(start + 'const I18N = '.length, end + 4)})`);
  const table = (window.SW2_I18N || {})['zh-TW'] || {};
  const empty = Object.entries(table).filter(([k, v]) => {
    try {
      const s = typeof v === 'function' ? v(new Proxy({}, { get: () => 1 })) : v;
      return typeof s !== 'string' || s.length === 0;
    } catch (e) { return true; }
  }).map(([k]) => k);
  return { en: Object.keys(base), tw: Object.keys(table), empty };
})()
"""

# what the user sees: the language bar and a few static and scripted strings
_VIEW_JS = r"""
(() => {
  const bar = document.getElementById('langbar');
  const text = sel => document.querySelector(sel)?.textContent.trim();
  return {
    lang: window.__lang,
    htmlLang: document.documentElement.lang,
    options: [...bar.options].map(o => [o.value, o.textContent]),
    active: bar.value,
    title: bar.title,
    label: bar.labels[0]?.textContent.trim(),
    useactive: text('[data-i18n="ui.useactive"]'),
    fsbrowse: text('[data-i18n="ui.fsbrowse"]'),
    asm: text('[data-i18n="t.fsTypeAsm"]'),
    prt: text('[data-i18n="t.fsTypePrt"]'),
    btFixed: text('[data-i18n="ui.btFixed"]'),
    btRevolute: text('[data-i18n="ui.btRevolute"]'),
  };
})()
"""


# where a page that never filled its language bar stopped
_PAGE_STATE_JS = r"""
JSON.stringify({
  href: location.href, readyState: document.readyState,
  leftPage: !!window.__sw2LeftPage, lang: window.__lang ?? null,
  options: document.querySelectorAll('#langbar option').length,
  active: document.getElementById('langbar')?.value ?? null,
  i18n: typeof window.t,
  // [file, HTTP status, body bytes] of each classic script the page fetched
  scripts: performance.getEntriesByType('resource')
    .filter(e => /\/(i18n[^/]*|boot)\.js$/.test(e.name))
    .map(e => [e.name.split('/').pop(), e.responseStatus, e.decodedBodySize]),
})
"""


class _NoBrowser(Exception):
    """The browser binary exists but never opened its DevTools endpoint."""


async def _session(base, browser):
    import websockets

    port = _free_port()
    profile = tempfile.mkdtemp(prefix="sw2robot-zhtw-")
    args = [browser, "--headless=new", f"--remote-debugging-port={port}",
            f"--user-data-dir={profile}", "--remote-allow-origins=*",
            "--no-first-run", "--window-size=1200,800", "--disable-gpu",
            "about:blank"]
    if os.name != "nt":
        args[1:1] = ["--no-sandbox", "--disable-setuid-sandbox"]
    log = tempfile.TemporaryFile()
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=log)
    try:
        page = None
        for _ in range(150):
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json") as r:
                    page = next(t for t in json.load(r) if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        if not page:
            log.seek(0)
            tail = log.read().decode("utf-8", "replace").strip()[-400:]
            raise _NoBrowser(f"{browser} did not open DevTools"
                             f" (exit code {proc.poll()}): {tail}")
        out = {"locale": {}}
        async with websockets.connect(page["webSocketDebuggerUrl"],
                                      max_size=2**26) as ws:
            cdp = _Cdp(ws)
            await cdp.call("Page.enable")

            async def load(url):
                # Mark the page being left, so a poll that still reaches it
                # (the navigation has not committed yet) is not taken for the
                # new page.  On a loaded runner the editor's ~100 scripts can
                # take a while, hence the deadline rather than a poll count.
                await cdp.eval("window.__sw2LeftPage = true")
                await cdp.call("Page.navigate", url=url)
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    try:
                        if await cdp.eval(
                                "!window.__sw2LeftPage"
                                " && !!document.querySelector('#langbar option')"
                                " && !!window.__lang"
                                # boot.js selects the language after the
                                # options are there: not before it has
                                " && document.getElementById('langbar').value"
                                " === window.__lang"):
                            return
                    except RuntimeError:
                        pass            # context replaced mid-navigation
                    await asyncio.sleep(0.1)
                state = await cdp.eval(_PAGE_STATE_JS)
                raise AssertionError(
                    f"{url}: the language bar never showed the page's language; page: {state}")

            await load(base + "/?lang=zh-TW")
            out["catalog"] = await cdp.eval(_CATALOG_JS)
            out["zh-TW"] = await cdp.eval(_VIEW_JS)

            # browser locale -> language, with no ?lang and no saved choice
            for pref in (["zh-TW"], ["zh-Hant"], ["zh-HK"], ["zh-Hant-TW"],
                         ["zh-CN"], ["zh"], ["en-US"]):
                script = await cdp.call(
                    "Page.addScriptToEvaluateOnNewDocument",
                    source=("localStorage.removeItem('sw2robot.lang');"
                            "Object.defineProperty(navigator, 'languages',"
                            f" {{ get: () => {json.dumps(pref)} }});"
                            "Object.defineProperty(navigator, 'language',"
                            f" {{ get: () => {json.dumps(pref[0])} }});"))
                await load(base + "/")
                out["locale"][pref[0]] = await cdp.eval("window.__lang")
                await cdp.call("Page.removeScriptToEvaluateOnNewDocument",
                               identifier=script["identifier"])
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        shutil.rmtree(profile, ignore_errors=True)


@pytest.fixture(scope="module")
def seen():
    browser = _chromium()
    if not browser:
        pytest.skip("no Chrome/Chromium/Edge found (set CHROME_PATH)")
    pytest.importorskip("websockets")

    from sw2robot.editor import webserver

    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        return asyncio.run(_session(f"http://127.0.0.1:{port}", browser))
    except _NoBrowser as e:
        # same rule as a missing browser: an environment gap, not a failure
        pytest.skip(str(e))
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_zh_tw_covers_every_english_key(seen):
    en, tw = seen["catalog"]["en"], seen["catalog"]["tw"]
    assert len(en) > 100, "could not read the English catalogue"
    assert sorted(set(en) - set(tw)) == [], "zh-TW lacks these keys"
    assert sorted(set(tw) - set(en)) == [], "zh-TW has keys English lacks"
    assert seen["catalog"]["empty"] == [], "zh-TW entries that render empty"


def test_language_bar_offers_traditional_chinese(seen):
    options = dict(seen["zh-TW"]["options"])
    assert options.get("zh-TW") == "繁體中文"
    # Simplified Chinese stays on offer next to it
    assert options.get("zh-CN") == "简体中文"


def test_selecting_zh_tw_renders_traditional_chinese(seen):
    v = seen["zh-TW"]
    assert v["lang"] == "zh-TW" and v["htmlLang"] == "zh-TW"
    assert v["active"] == "zh-TW"
    assert v["title"] == "顯示語言"
    assert v["label"] == "語言"
    # SolidWorks Traditional Chinese UI terms
    assert "組合件" in v["asm"], v["asm"]
    assert "零件" in v["prt"], v["prt"]
    assert v["btFixed"] == "固定"
    assert "旋轉" in v["btRevolute"], v["btRevolute"]


# Simplified-only characters, and mainland terms written in Traditional
# characters (a character conversion of zh-CN would keep them), that a Taiwan
# UI does not use.
SIMPLIFIED = "们这为时会将单击档装体组导认网络视频项载软标设读写选删览开关错误应显"
MAINLAND_TERMS = ("默認", "界面", "文件夾", "裝配體", "鼠標", "屏幕", "信息",
                  "軟件", "菜單", "加載", "窗口", "數據", "視頻", "點擊")


def test_zh_tw_uses_taiwan_wording(seen):
    # the bar lists each language in its own script (简体中文), so skip it
    view = {k: v for k, v in seen["zh-TW"].items() if k != "options"}
    rendered = json.dumps(view, ensure_ascii=False)
    hits = sorted({c for c in rendered if c in SIMPLIFIED})
    assert hits == [], f"Simplified characters shown: {hits}"
    src = (Path(__file__).resolve().parents[1] / "sw2robot" / "editor" / "web"
           / "i18n.zh-TW.js").read_text(encoding="utf-8")
    assert sorted({c for c in src if c in SIMPLIFIED}) == []
    assert [t for t in MAINLAND_TERMS if t in src] == []


@pytest.mark.parametrize("pref,want", [
    ("zh-TW", "zh-TW"), ("zh-Hant", "zh-TW"), ("zh-HK", "zh-TW"),
    ("zh-Hant-TW", "zh-TW"), ("zh-CN", "zh-CN"), ("zh", "zh-CN"),
    ("en-US", "en"),
])
def test_browser_locale_picks_language(seen, pref, want):
    assert seen["locale"][pref] == want
