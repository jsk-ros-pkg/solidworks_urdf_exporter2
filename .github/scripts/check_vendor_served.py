"""Check that an editor server serves every file web/vendor.json vendors.

Usage: python .github/scripts/check_vendor_served.py <base url>
"""
import json
import sys
import urllib.request

MANIFEST = "sw2robot/editor/web/vendor.json"


def main(base):
    with open(MANIFEST, encoding="utf-8") as f:
        manifest = json.load(f)
    paths = [f"{pkg['name']}/{rel}" for pkg in manifest["packages"]
             for rel in pkg["files"] + [e["path"] for e in pkg.get("extra_files", [])]]
    # straight to the server, whatever proxy the environment names
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    bad = []
    for rel in paths:
        try:
            with opener.open(f"{base}/vendor/{rel}") as r:
                if r.status != 200 or not r.read():
                    bad.append(f"{rel}: {r.status}")
        except OSError as e:
            bad.append(f"{rel}: {e}")
    if bad:
        print("not served:\n  " + "\n  ".join(bad))
        return 1
    print(f"{len(paths)} vendored files served")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1].rstrip("/")))
