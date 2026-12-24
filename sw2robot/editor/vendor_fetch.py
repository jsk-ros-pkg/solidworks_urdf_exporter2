"""Fetch the web editor's third-party browser libraries into ``web/vendor/``.

The editor page imports three.js and urdf-loader as ES modules.  They are not
committed to git; ``web/vendor.json`` pins each npm tarball by version and by
the registry's sha512 ``integrity``, and this module downloads the tarball,
verifies it, and extracts only the files the manifest lists into
``web/vendor/<name>/``.  A mismatched hash is an error, never a warning.  The
npm registry is the only host it needs: a file no tarball ships (a LICENSE) is
kept in git and copied.  A download that fails in a way that can pass (a busy
server, a dropped connection) is tried again.

It runs from the hatchling build hook (``hatch_build.py``) on every wheel,
sdist and editable build, and from ``build_exe.py`` before PyInstaller, so an
installed or frozen editor always carries the files.  Run it by hand after
deleting ``web/vendor/``::

    python -m sw2robot.editor.vendor_fetch          # fetch if missing / stale
    python -m sw2robot.editor.vendor_fetch --check  # exit 1 if missing / stale
    python -m sw2robot.editor.vendor_fetch --force  # re-download everything

Standard library only, and no imports from the ``sw2robot`` package: the build
hook loads this file by path before any dependency is installed.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import io
import json
import os
import posixpath
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(HERE, "web")
MANIFEST = os.path.join(WEB_DIR, "vendor.json")
VENDOR_DIR = os.path.join(WEB_DIR, "vendor")
# records which manifest the extracted tree came from; not a dotfile so the
# sdist keeps it and a wheel built from that sdist needs no network
STAMP_NAME = "manifest.sha256"
TARBALL_ROOT = "package/"
DOWNLOAD_TIMEOUT_S = 60
# seconds to wait before each new try of a download that failed in passing
RETRY_WAITS_S = (2, 5, 15, 30)
# HTTP answers that can be different a moment later; any other one is final
PASSING_HTTP = frozenset({408, 425, 429, 500, 502, 503, 504})
FETCH_HINT = ("reinstall sw2robot, or from a source checkout run "
              "`python -m sw2robot.editor.vendor_fetch`")


class VendorError(RuntimeError):
    """A download, integrity or manifest problem; the vendored tree is unusable."""


def load_manifest(manifest_path=MANIFEST):
    """Read the manifest and return ``(packages, digest)``.

    Parameters
    ----------
    manifest_path : str
        Path to ``vendor.json``.

    Returns
    -------
    packages : list of dict
        The ``packages`` entries.
    digest : str
        sha256 hex of the manifest bytes, written to the stamp file.
    """
    with open(manifest_path, "rb") as f:
        raw = f.read()
    data = json.loads(raw)
    packages = data.get("packages")
    if not isinstance(packages, list) or not packages:
        raise VendorError(f"{manifest_path}: no 'packages' list")
    for pkg in packages:
        for key in ("name", "version", "tarball", "integrity", "files"):
            if key not in pkg:
                raise VendorError(f"{manifest_path}: package entry without "
                                  f"'{key}': {pkg}")
        for rel in _all_rel_paths(pkg):
            _check_rel(rel)
        for extra in pkg.get("extra_files", []):
            for key in ("source", "sha256"):
                if key not in extra:
                    raise VendorError(f"{manifest_path}: extra file without "
                                      f"'{key}': {extra}")
            _check_rel(extra["source"])
    return packages, hashlib.sha256(raw).hexdigest()


def _all_rel_paths(pkg):
    return list(pkg["files"]) + [e["path"] for e in pkg.get("extra_files", [])]


def _check_rel(rel):
    norm = posixpath.normpath(rel)
    if norm != rel or rel.startswith(("/", "../")) or rel == ".." or "\\" in rel:
        raise VendorError(f"unsafe or non-normalised path in manifest: {rel!r}")


def expected_files(packages, vendor_dir=VENDOR_DIR):
    """Absolute paths of every file the manifest puts under ``vendor_dir``.

    Parameters
    ----------
    packages : list of dict
        Manifest ``packages`` entries.
    vendor_dir : str
        Destination root.

    Returns
    -------
    list of str
    """
    return [os.path.join(vendor_dir, pkg["name"], *rel.split("/"))
            for pkg in packages for rel in _all_rel_paths(pkg)]


def missing_files(manifest_path=MANIFEST, vendor_dir=VENDOR_DIR):
    """Manifest files absent from ``vendor_dir`` (empty when complete).

    Parameters
    ----------
    manifest_path : str
        Path to ``vendor.json``.
    vendor_dir : str
        Destination root.

    Returns
    -------
    list of str
        Paths relative to ``vendor_dir``, ``/``-separated.
    """
    packages, _ = load_manifest(manifest_path)
    return [os.path.relpath(p, vendor_dir).replace(os.sep, "/")
            for p in expected_files(packages, vendor_dir)
            if not os.path.isfile(p)]


def is_current(manifest_path=MANIFEST, vendor_dir=VENDOR_DIR):
    """True when every file is present and the stamp matches the manifest.

    Parameters
    ----------
    manifest_path : str
        Path to ``vendor.json``.
    vendor_dir : str
        Destination root.

    Returns
    -------
    bool
    """
    packages, digest = load_manifest(manifest_path)
    stamp = os.path.join(vendor_dir, STAMP_NAME)
    if not os.path.isfile(stamp):
        return False
    with open(stamp, encoding="utf-8") as f:
        if f.read().strip() != digest:
            return False
    return all(os.path.isfile(p) for p in expected_files(packages, vendor_dir))


def _download(url, log=print):
    """The bytes at ``url``, trying again after each of :data:`RETRY_WAITS_S`
    when the failure can pass.

    Raises
    ------
    VendorError
        On an answer that will not change (404), or when every try failed.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "sw2robot-vendor-fetch"})
    for n, wait in enumerate([*RETRY_WAITS_S, None], start=1):
        try:
            with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT_S) as r:
                return r.read()
        # HTTPException: the connection closed before the whole body came
        except (OSError, http.client.HTTPException) as e:
            final = (isinstance(e, urllib.error.HTTPError)
                     and e.code not in PASSING_HTTP)
            if final or wait is None:
                raise VendorError(f"download failed after {n} "
                                  f"{'try' if n == 1 else 'tries'}: "
                                  f"{url}: {e!r}") from e
            log(f"[vendor_fetch] {url}: {e!r}; trying again in {wait} s")
            time.sleep(wait)


def verify_integrity(data, integrity, what):
    """Check ``data`` against an npm SRI string (``sha512-<base64>``).

    Parameters
    ----------
    data : bytes
        The downloaded tarball.
    integrity : str
        ``dist.integrity`` from the npm registry.
    what : str
        Label for the error message.

    Raises
    ------
    VendorError
        On an unsupported algorithm or a mismatch.
    """
    algo, _, want = integrity.partition("-")
    if algo != "sha512":
        raise VendorError(f"{what}: unsupported integrity algorithm {algo!r} "
                          "(expected sha512)")
    got = base64.b64encode(hashlib.sha512(data).digest()).decode("ascii")
    if got != want:
        raise VendorError(f"{what}: sha512 integrity mismatch "
                          f"(expected {want}, got {got})")


def _extract_package(pkg, out_root, source_root, log):
    label = f"{pkg['name']}@{pkg['version']}"
    data = _download(pkg["tarball"], log)
    verify_integrity(data, pkg["integrity"], label)
    dest = os.path.join(out_root, pkg["name"])
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for rel in pkg["files"]:
            try:
                member = tar.getmember(TARBALL_ROOT + rel)
            except KeyError:
                raise VendorError(f"{label}: {TARBALL_ROOT}{rel} is not in "
                                  "the tarball") from None
            if not member.isfile():
                raise VendorError(f"{label}: {rel} is not a regular file")
            src = tar.extractfile(member)
            if src is None:
                raise VendorError(f"{label}: cannot read {rel}")
            _write(os.path.join(dest, *rel.split("/")), src.read())
    for extra in pkg.get("extra_files", []):
        source = os.path.join(source_root, *extra["source"].split("/"))
        try:
            with open(source, "rb") as f:
                body = f.read()
        except OSError as e:
            raise VendorError(f"{label}: cannot read {extra['path']}: {e}") from e
        got = hashlib.sha256(body).hexdigest()
        if got != extra["sha256"]:
            raise VendorError(f"{label}: {extra['path']} sha256 mismatch "
                              f"(expected {extra['sha256']}, got {got})")
        _write(os.path.join(dest, *extra["path"].split("/")), body)


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def fetch(manifest_path=MANIFEST, vendor_dir=VENDOR_DIR, force=False, log=print):
    """Populate ``vendor_dir`` from the manifest unless it is already current.

    The new tree is built next to ``vendor_dir`` and swapped in only once
    every package verified, so a failed run never leaves a half-filled tree
    behind a valid-looking stamp.

    Parameters
    ----------
    manifest_path : str
        Path to ``vendor.json``.
    vendor_dir : str
        Destination root.
    force : bool
        Re-download even when the stamp matches.
    log : callable
        Progress sink.

    Returns
    -------
    bool
        True when files were downloaded, False when the tree was current.

    Raises
    ------
    VendorError
        On any download, integrity or manifest problem.
    """
    if not force and is_current(manifest_path, vendor_dir):
        return False
    packages, digest = load_manifest(manifest_path)
    staging = vendor_dir + ".partial"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        for pkg in packages:
            log(f"[vendor_fetch] {pkg['name']}@{pkg['version']} <- {pkg['tarball']}")
            _extract_package(pkg, staging, os.path.dirname(manifest_path), log)
        _write(os.path.join(staging, STAMP_NAME), (digest + "\n").encode("ascii"))
        shutil.rmtree(vendor_dir, ignore_errors=True)
        os.replace(staging, vendor_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    log(f"[vendor_fetch] wrote {vendor_dir}")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Fetch the web editor's three.js / urdf-loader files.")
    ap.add_argument("--force", action="store_true",
                    help="re-download even when the files are current")
    ap.add_argument("--check", action="store_true",
                    help="only report; exit 1 when files are missing or stale")
    args = ap.parse_args(argv)
    try:
        if args.check:
            if is_current():
                print(f"[vendor_fetch] {VENDOR_DIR} is current")
                return 0
            missing = missing_files()
            print(f"[vendor_fetch] {VENDOR_DIR} is missing or stale "
                  f"({len(missing)} file(s) missing)", file=sys.stderr)
            return 1
        if not fetch(force=args.force):
            print(f"[vendor_fetch] {VENDOR_DIR} is current")
    except VendorError as e:
        print(f"[vendor_fetch] ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
