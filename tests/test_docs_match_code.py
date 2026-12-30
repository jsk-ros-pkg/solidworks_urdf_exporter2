"""Statements in the docs that the code decides: each is read from the code."""
import re
from pathlib import Path

from sw2robot.exporter import build
from sw2robot.exporter.state import SCHEMA_VERSION

ROOT = Path(__file__).resolve().parent.parent


def _option_strings(main_module, monkeypatch):
    import argparse
    monkeypatch.setattr("sys.argv", ["prog"])
    seen = []
    orig = argparse.ArgumentParser.parse_args

    def capture(self, *a, **k):
        seen.extend(s for act in self._actions for s in act.option_strings)
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = capture
    try:
        try:
            main_module.main()
        except SystemExit:
            pass
    finally:
        argparse.ArgumentParser.parse_args = orig
    return set(seen)


def test_readme_schema_version_is_the_code_one():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    found = re.findall(r"`schema_version` is (\d+)", text)
    assert found == [str(SCHEMA_VERSION)]


def test_tutorials_do_not_say_reextract_overwrites_the_config():
    for name in ("tutorial.md", "tutorial.ja.md"):
        text = (ROOT / "docs" / name).read_text(encoding="utf-8")
        assert "writes a fresh" not in text
        assert "上書きされる" not in text
        assert "--fresh-config" in text


def test_readme_variant_options_are_options_of_build(monkeypatch):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    para = text.split("--variant modules --ros2", 1)[1].split("makes its package", 1)[0]
    opts = set(re.findall(r"`(--[a-z0-9-]+)", para))
    assert opts and opts <= _option_strings(build, monkeypatch)
