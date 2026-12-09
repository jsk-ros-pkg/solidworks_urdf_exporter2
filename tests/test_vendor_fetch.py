"""The web editor's three.js / urdf-loader come from web/vendor/, not a CDN.

``sw2robot/editor/web/vendor.json`` pins the npm tarballs; ``vendor_fetch``
downloads, sha512-checks and extracts them.  These tests stay offline: the
fetch runs against a tarball built here and served as a ``file://`` URL.
"""

import base64
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

import pytest

from sw2robot.editor import vendor_fetch

WEB = Path(vendor_fetch.WEB_DIR)


def _tgz(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, body in files.items():
            info = tarfile.TarInfo("package/" + name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    return buf.getvalue()


def _sri(data):
    return "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode()


def _manifest(tmp_path, data, integrity):
    tgz = tmp_path / "pkg.tgz"
    tgz.write_bytes(data)
    manifest = tmp_path / "vendor.json"
    manifest.write_text(json.dumps({"packages": [{
        "name": "lib", "version": "1.0.0", "tarball": tgz.as_uri(),
        "integrity": integrity, "files": ["LICENSE", "src/a.js"]}]}))
    return manifest


def test_fetch_extracts_only_listed_files_and_stamps(tmp_path):
    data = _tgz({"LICENSE": b"MIT", "src/a.js": b"export {};",
                 "src/unlisted.js": b"x"})
    manifest = _manifest(tmp_path, data, _sri(data))
    out = tmp_path / "vendor"
    assert vendor_fetch.fetch(str(manifest), str(out), log=lambda _m: None)
    assert (out / "lib" / "src" / "a.js").read_bytes() == b"export {};"
    assert not (out / "lib" / "src" / "unlisted.js").exists()
    assert vendor_fetch.is_current(str(manifest), str(out))
    # current -> no second download
    assert not vendor_fetch.fetch(str(manifest), str(out), log=lambda _m: None)


def test_integrity_mismatch_fails_and_writes_nothing(tmp_path):
    data = _tgz({"LICENSE": b"MIT", "src/a.js": b"export {};"})
    manifest = _manifest(tmp_path, data, _sri(b"something else"))
    out = tmp_path / "vendor"
    with pytest.raises(vendor_fetch.VendorError, match="integrity mismatch"):
        vendor_fetch.fetch(str(manifest), str(out), log=lambda _m: None)
    assert not out.exists()
    assert not (tmp_path / "vendor.partial").exists()


def test_manifest_rejects_escaping_paths(tmp_path):
    manifest = tmp_path / "vendor.json"
    manifest.write_text(json.dumps({"packages": [{
        "name": "lib", "version": "1", "tarball": "x", "integrity": "sha512-x",
        "files": ["../evil.js"]}]}))
    with pytest.raises(vendor_fetch.VendorError, match="unsafe"):
        vendor_fetch.load_manifest(str(manifest))


def test_page_imports_resolve_to_vendored_files():
    """Every bare import the page makes maps (via the importmap) to a file the
    manifest vendors, and nothing points at a remote URL."""
    packages, _ = vendor_fetch.load_manifest()
    vendored = {f"./vendor/{p['name']}/{f}" for p in packages for f in p["files"]}
    html = (WEB / "index.html").read_text(encoding="utf-8")
    imap = json.loads(re.search(r'<script type="importmap">(.*?)</script>',
                                html, re.S).group(1))["imports"]
    assert not [v for v in imap.values() if "://" in v], imap

    def resolve(spec):
        if spec in imap:
            return imap[spec]
        prefix = max((k for k in imap if k.endswith("/") and spec.startswith(k)),
                     key=len, default=None)
        assert prefix, f"{spec} has no importmap entry"
        return imap[prefix] + spec[len(prefix):]

    specs = set()
    for js in WEB.glob("*.js"):
        src = js.read_text(encoding="utf-8")
        assert not re.search(r"import\s*\(?\s*['\"]https?://", src), js.name
        specs |= set(re.findall(r"import\(\s*['\"]([^'\"./][^'\"]*)['\"]", src))
    assert specs, "found no bare imports in web/*.js"
    for spec in specs:
        assert resolve(spec) in vendored, spec


def test_licenses_are_vendored():
    packages, _ = vendor_fetch.load_manifest()
    for pkg in packages:
        paths = pkg["files"] + [e["path"] for e in pkg.get("extra_files", [])]
        assert "LICENSE" in paths, pkg["name"]
