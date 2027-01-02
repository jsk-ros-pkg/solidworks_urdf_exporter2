"""The part-frame cache also carries each part's reference axes (#89).

The part feature walk now reads coordinate systems and reference axes
together, so the cache that lets an unchanged part skip that walk must
remember both.  A cache written before axes were recorded says nothing about
a part's axes and must not be trusted.
"""
import json

from sw2robot.exporter import export as export_mod
from sw2robot.exporter.state import CoordinateSystemState, ReferenceAxisState

_EYE = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def test_cache_round_trips_part_axes(tmp_path):
    part = tmp_path / "carriage.sldprt"
    part.write_bytes(b"cad")
    src = str(part)
    frames = {src: [CoordinateSystemState(name="mount",
                                          document_from_frame=_EYE)]}
    axes = {src: [ReferenceAxisState(name="mount_axis",
                                     document_point=[0.0, 0.0, 0.1],
                                     document_direction=[0.0, 0.0, 1.0])]}
    export_mod._part_frames_cache_save(str(tmp_path), frames,
                                       {src.lower(): src}, axes)

    got_frames, got_axes, scanned = export_mod._part_frames_cache_load(
        str(tmp_path))

    assert scanned == {src.lower(): src}
    assert [f.name for f in got_frames[src]] == ["mount"]
    assert [a.name for a in got_axes[src]] == ["mount_axis"]


def test_cache_without_axes_is_rescanned(tmp_path):
    part = tmp_path / "carriage.sldprt"
    part.write_bytes(b"cad")
    st = part.stat()
    (tmp_path / export_mod.PART_FRAMES_CACHE).write_text(json.dumps({
        "version": 1,
        "parts": {str(part).lower(): {
            "path": str(part), "mtime": st.st_mtime, "size": st.st_size,
            "frames": []}},
    }), encoding="utf-8")

    assert export_mod._part_frames_cache_load(str(tmp_path)) == ({}, {}, {})


def test_frames_of_a_cache_without_axes_survive_an_extraction_without_a_scan(
        tmp_path):
    # the default extraction does not open part files: the frames an older
    # version cached must stay, and the part must still be scanned later
    part = tmp_path / "carriage.sldprt"
    part.write_bytes(b"cad")
    src = str(part)
    st = part.stat()
    frame = CoordinateSystemState(name="mount", document_from_frame=_EYE)
    (tmp_path / export_mod.PART_FRAMES_CACHE).write_text(json.dumps({
        "version": 1,
        "parts": {src.lower(): {
            "path": src, "mtime": st.st_mtime, "size": st.st_size,
            "frames": [frame.model_dump()]}},
    }), encoding="utf-8")

    for _extraction in range(2):
        frames, axes, scanned = export_mod._part_frames_cache_load(
            str(tmp_path))
        assert (frames, axes, scanned) == ({src: [frame]}, {}, {})
        export_mod._part_frames_cache_save(str(tmp_path), frames, scanned,
                                           axes)
