"""A URDF the build rewrites is never seen half-written.

The editor's collision fit and auto-limits read the package URDF while a save
rebuilds it.  Writing with ``open(path, "w")`` empties the file first, so a
reader in that window parsed an empty file ("no element found: line 1,
column 0").  The writers now write a temporary file and swap it in with
``os.replace``: at the moment of the swap the old URDF is still whole and the
new one is complete."""
import os
import xml.etree.ElementTree as ET

import pytest
from test_frame_only import _model_with_frame_only

from sw2robot.exporter import urdf_writer

REAL_REPLACE = os.replace


def test_a_rewritten_urdf_is_whole_at_every_moment(tmp_path, monkeypatch):
    out = tmp_path / "urdf" / "demo.urdf"
    urdf_writer.write_urdf(_model_with_frame_only(), str(out))
    old = out.read_text(encoding="utf-8")
    seen = []

    def spy(src, dst):
        if os.fspath(dst) == str(out):
            # a reader at this moment sees the old URDF, whole
            assert out.read_text(encoding="utf-8") == old
            ET.fromstring(open(src, encoding="utf-8").read())
            seen.append(os.path.basename(src))
        REAL_REPLACE(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    model = _model_with_frame_only()
    model.name = "demo_renamed"
    urdf_writer.write_urdf(model, str(out))
    assert len(seen) == 1
    # the temporary file is hidden and is not a *.urdf a reader could pick
    assert seen[0].startswith(".") and seen[0].endswith(".tmp")
    assert 'name="demo_renamed"' in out.read_text(encoding="utf-8")
    assert sorted(os.listdir(out.parent)) == ["demo.urdf"]


def test_a_replace_windows_refuses_for_a_moment_is_retried(tmp_path,
                                                           monkeypatch):
    """Windows refuses the replace while a reader has the file open."""
    path = tmp_path / "a.urdf"
    path.write_text("<robot name='old'/>", encoding="utf-8")
    refusals = [PermissionError("in use")] * 2

    def flaky(src, dst):
        if refusals:
            raise refusals.pop()
        REAL_REPLACE(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    monkeypatch.setattr(urdf_writer, "REPLACE_WAIT_S", 0.0)
    urdf_writer.replace_text(str(path), "<robot name='new'/>")
    assert path.read_text(encoding="utf-8") == "<robot name='new'/>"
    assert os.listdir(tmp_path) == ["a.urdf"]


def test_a_replace_refused_for_good_leaves_the_old_file(tmp_path,
                                                        monkeypatch):
    path = tmp_path / "a.urdf"
    path.write_text("<robot name='old'/>", encoding="utf-8")

    def refuse(src, dst):
        raise PermissionError("in use")

    monkeypatch.setattr(os, "replace", refuse)
    monkeypatch.setattr(urdf_writer, "REPLACE_WAIT_S", 0.0)
    with pytest.raises(PermissionError):
        urdf_writer.replace_text(str(path), "<robot name='new'/>")
    assert path.read_text(encoding="utf-8") == "<robot name='old'/>"
    assert os.listdir(tmp_path) == ["a.urdf"]
