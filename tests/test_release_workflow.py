"""Static checks of release.yml, the workflow that freezes the binaries."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

RELEASE_YML = (Path(__file__).resolve().parents[1] / ".github" / "workflows"
               / "release.yml")
# The runners #117 chose for the Linux binaries: Ubuntu 22.04 has glibc 2.35,
# and a binary frozen against it also runs on 24.04 (glibc 2.38), while one
# frozen on ubuntu-latest (24.04) fails on 22.04 with "GLIBC_2.38 not found".
OLDEST_GLIBC_RUNNERS = {"x64": "ubuntu-22.04", "arm64": "ubuntu-22.04-arm"}


# Regression: #113
def test_issue_113_linux_binaries_are_built_on_the_oldest_glibc_runner():
    with RELEASE_YML.open(encoding="utf-8") as fh:
        wf = yaml.safe_load(fh)
    linux = [entry for entry in wf["jobs"]["build"]["strategy"]["matrix"][
        "include"] if entry["os"] == "linux"]
    assert linux
    for entry in linux:
        assert entry["runner"] == OLDEST_GLIBC_RUNNERS[entry["arch"]], entry
