"""sw2robot-scrub: finding and masking personal metadata in SOLIDWORKS files.

The files are built here in the container layout SOLIDWORKS 2015+ writes (a
ZIP with disguised signatures and nibble-swapped names), so the tests need no
CAD file and no SolidWorks.
"""

import struct
import zlib

import pytest

from sw2robot.exporter import sw_metadata as m

CORE = (b'<?xml version="1.0"?><cp:coreProperties xmlns:cp="x" xmlns:dc="y">'
        b"<dc:lastModifiedBy>alice</dc:lastModifiedBy>"
        b"<dcterms:created>2026-01-01T00:00:00Z</dcterms:created></cp:coreProperties>")
INFO = (b'<Properties><property name="SW-Author" pid="9"><vt:lpstr></vt:lpstr></property>'
        b'<property name="SW-Last Saved By" pid="16"><vt:lpstr>alice</vt:lpstr></property>'
        b'<property name="SW-Folder Name" pid="5"><vt:lpstr>C:\\Users\\alice\\proj\\cad\\'
        b'</vt:lpstr></property>'
        b'<property name="SW-Created Date" pid="14"><vt:lpstr>2026/01/01</vt:lpstr></property>'
        b"</Properties>")
CUSTOM = (b'<Properties><propertySection name="UserDefinedProperties" fmtid="{x}">'
          b'<property name="Company" pid="2" TypeID="30"><vt:lpstr>ACME Robotics</vt:lpstr>'
          b"<FPVals><vt:lpstr>ACME Robotics</vt:lpstr></FPVals></property>"
          b'<property name="ParasolidId" pid="4" TypeID="0"><vt:i4>27</vt:i4>'
          b"<FPVals><vt:i4>27</vt:i4></FPVals></property>"
          b"</propertySection></Properties>")
REF = "C:\\Users\\alice\\proj\\cad\\arm.SLDPRT"
# a binary stream: a referenced path and the saver's name as UTF-16, plus bytes
# that spell a path or a short name only by chance (as tessellation data does)
CMGR = (b"\x00\x01" + REF.encode("utf-16-le") + b"\x00\x00\x07"
        + "alice".encode("utf-16-le") + b"\x10D:\\H\x1c\xbbqe\x00"
        + "qe".encode("utf-16-le") + b"\xff\xfe\xff\x0d"
        + "ACME Robotics".encode("utf-16-le") + b"\x00" * 8)
GEOMETRY = bytes(range(256)) * 8


def _swap(name: bytes) -> bytes:
    return bytes(((c << 4) & 0xF0) | (c >> 4) for c in name)


def build(streams) -> bytes:
    """A SOLIDWORKS-style container holding ``streams`` ({name: bytes})."""
    out = bytearray(b"\x0a\xa7\xc9\xa4\x00\x00\x00\x04")
    central = []
    for name, data in streams.items():
        comp = zlib.compressobj(6, zlib.DEFLATED, -15)
        packed = comp.compress(data) + comp.flush()
        crc = zlib.crc32(data)
        raw_name = _swap(name.encode())
        local = len(out) - 8
        out += b"\x11\x22\x33\x44" + m.MARKER + struct.pack(
            "<HHIIIHH", 0x3931, 0x1a71, crc, len(packed), len(data), len(raw_name), 0)
        out += raw_name + packed
        central.append((crc, len(packed), len(data), raw_name, local))
    for crc, packed, size, raw_name, local in central:
        out += b"\xa0\xc2\xd7\x4e\x00\x00" + m.MARKER + struct.pack(
            "<HHIIIHHHHHII", 0x3931, 0x1a71, crc, packed, size, len(raw_name),
            0, 0, 0, 0, 0, local) + raw_name
    out += b"\x00" * 22
    return bytes(out)


@pytest.fixture
def blob():
    return build({"docProps/core.xml": CORE,
                  "docProps/ISolidWorksInformation.xml": INFO,
                  "docProps/custom.xml": CUSTOM,
                  "Contents/CMgr": CMGR,
                  "Contents/Geometry": GEOMETRY})


def test_reads_every_stream(blob):
    names = [e.name for e in m.read_entries(blob)]
    assert names == ["docProps/core.xml", "docProps/ISolidWorksInformation.xml",
                     "docProps/custom.xml", "Contents/CMgr", "Contents/Geometry"]


def test_check_reports_people_paths_and_properties(blob):
    findings = m.scan_entries(m.read_entries(blob))
    got = {(f.kind, f.name, f.value) for f in findings}
    assert ("property", "lastModifiedBy", "alice") in got
    assert ("property", "last saved by", "alice") in got
    assert ("property", "folder", "C:\\Users\\alice\\proj\\cad\\") in got
    assert ("path", "absolute path", REF) in got
    assert ("account", "account in a path", "alice") in got
    assert ("custom-property", "Company", "ACME Robotics") in got
    dates = [f for f in findings if f.kind == "date"]
    assert dates and not any(f.personal for f in dates)
    # chance bytes in binary data are not paths
    assert not any(f.value.startswith("D:\\H") for f in findings)


def test_clean_masks_in_place_and_keeps_the_layout(blob):
    cleaned, changed = m.clean_blob(blob)
    assert len(cleaned) == len(blob)
    assert set(changed) == {"docProps/core.xml", "docProps/ISolidWorksInformation.xml",
                            "docProps/custom.xml", "Contents/CMgr"}
    entries = {e.name: e.data for e in m.read_entries(cleaned)}
    assert len(entries) == 5
    for data in entries.values():
        assert b"alice" not in data and "alice".encode("utf-16-le") not in data
        assert b"ACME" not in data and "ACME".encode("utf-16-le") not in data
    cmgr = entries["Contents/CMgr"]
    # folders masked, drive and file name kept, every length unchanged
    assert "C:\\_____\\_____\\____\\___\\arm.SLDPRT".encode("utf-16-le") in cmgr
    assert len(cmgr) == len(CMGR)
    # what only looks like a path or a short name is left alone
    assert b"D:\\H\x1c\xbbqe\x00" + "qe".encode("utf-16-le") in cmgr
    assert entries["Contents/Geometry"] == GEOMETRY
    assert not [f for f in m.scan_entries(m.read_entries(cleaned)) if f.personal]


def test_clean_updates_the_central_directory_crc(blob):
    cleaned, _ = m.clean_blob(blob)
    entries = m.read_entries(cleaned)
    records = m._central_records(cleaned, entries)
    for entry in entries:
        assert records[entry.header], entry.name
        for at in records[entry.header]:
            (crc,) = struct.unpack_from("<I", cleaned, at + len(m.MARKER) + 4)
            assert crc == zlib.crc32(entry.data), entry.name


def test_keep_custom_and_extra_terms(blob):
    cleaned, _ = m.clean_blob(blob, terms=["proj"], keep_custom=True)
    entries = {e.name: e.data for e in m.read_entries(cleaned)}
    assert b"ACME Robotics" in entries["docProps/custom.xml"]
    assert b"proj" not in entries["docProps/ISolidWorksInformation.xml"]


def test_unreadable_file_is_an_error_not_clean(tmp_path):
    bogus = tmp_path / "x.SLDPRT"
    bogus.write_bytes(b"not a solidworks file" * 10)
    report = m.check([str(tmp_path)])
    assert not report["ok"] and "error" in report["files"][0]
    with pytest.raises(ValueError):
        m.clean_blob(bogus.read_bytes())


def test_cli_clean_writes_copies(tmp_path, blob):
    src = tmp_path / "cad"
    src.mkdir()
    (src / "arm.SLDASM").write_bytes(blob)
    out = tmp_path / "public"
    assert m.main(["check", str(src)]) == 1
    assert m.main(["clean", str(src), "-o", str(out)]) == 0
    assert (src / "arm.SLDASM").read_bytes() == blob
    assert m.main(["check", str(out)]) == 0


def test_numeric_properties_are_left_alone(blob):
    """A mask is not a number: SolidWorks refuses a file whose vt:i4 holds one."""
    findings = m.scan_entries(m.read_entries(blob))
    assert not [f for f in findings if f.name == "ParasolidId"]
    cleaned, _ = m.clean_blob(blob)
    custom = {e.name: e.data for e in m.read_entries(cleaned)}["docProps/custom.xml"]
    assert b"<vt:i4>27</vt:i4><FPVals><vt:i4>27</vt:i4>" in custom


GRAPH = {
    "robot_name": "r",
    "source_assembly": "C:\\Users\\alice\\cad\\robot.SLDASM",
    "components": [
        {"name": "a-1", "part_path": "C:\\Users\\alice\\cad\\arm.SLDPRT"},
        {"name": "a-2", "part_path": "C:\\Users\\alice\\cad\\arm.SLDPRT"},
        {"name": "b-1", "part_path": "C:\\Program Files\\SOLIDWORKS\\lib\\bolt.SLDPRT"},
    ],
}


def _graph(tmp_path, document=GRAPH):
    import json

    path = tmp_path / "pkg" / "graph.json"
    path.parent.mkdir()
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


def test_graph_check_reports_paths_and_account(tmp_path):
    report = m.check([str(_graph(tmp_path).parent)])
    assert not report["ok"]
    assert report["accounts"] == {"alice"}


def test_graph_clean_keeps_file_names_layout_and_sameness(tmp_path):
    import json

    path = _graph(tmp_path)
    before = path.read_text(encoding="utf-8")
    assert m.main(["clean", "--in-place", str(path)]) == 0
    after = path.read_text(encoding="utf-8")
    assert len(after) == len(before) and "alice" not in after
    doc = json.loads(after)
    assert doc["source_assembly"].endswith("\\robot.SLDASM")
    parts = [c["part_path"] for c in doc["components"]]
    assert parts[0] == parts[1] and parts[0].endswith("\\arm.SLDPRT")
    assert parts[2] == GRAPH["components"][2]["part_path"]   # install folder kept
    assert m.check([str(path)])["ok"]


def test_graph_clean_refuses_to_merge_two_parts(tmp_path):
    document = {"components": [
        {"part_path": "C:\\Users\\alice\\one\\arm.SLDPRT"},
        {"part_path": "C:\\Users\\alice\\two\\arm.SLDPRT"},
    ]}
    path = _graph(tmp_path, document)
    with pytest.raises(ValueError, match="all read"):
        m.clean_graph(path.read_text(encoding="utf-8"))
