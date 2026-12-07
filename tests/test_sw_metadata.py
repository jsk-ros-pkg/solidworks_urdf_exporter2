"""sw2robot-scrub: finding and masking personal metadata in SOLIDWORKS files.

The files are built here in the container layout SOLIDWORKS 2015+ writes (a
ZIP with disguised signatures and nibble-swapped names), so the tests need no
CAD file and no SolidWorks.
"""

import io
import struct
import zipfile
import zlib

import numpy as np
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


def test_mesh_cache_manifest_is_checked_and_cleaned_in_a_folder(tmp_path):
    import json

    from sw2robot.exporter import mesh

    meshes = tmp_path / "pkg" / "meshes"
    meshes.mkdir(parents=True)
    plain, textured = meshes / "arm.3dxml", meshes / "lid.3dxml"
    mesh._manifest_record(str(meshes), str(plain),
                          "C:\\Users\\alice\\cad\\arm.SLDPRT", "Default",
                          textures=[])
    manifest = meshes / "cache_manifest.json"
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    # a texture image is a key, recorded with its mtime as on Windows
    doc["lid.3dxml"] = {"source": "C:\\Users\\alice\\cad\\lid.SLDPRT",
                        "config": "Default",
                        "textures": {"C:\\Users\\alice\\img\\wood.png": 1.0}}
    manifest.write_text(json.dumps(doc, indent=1), encoding="utf-8")

    report = m.check([str(tmp_path / "pkg")])
    assert not report["ok"] and report["accounts"] == {"alice"}
    assert m.main(["clean", str(tmp_path / "pkg"), "--in-place"]) == 0
    assert m.main(["check", str(tmp_path / "pkg")]) == 0
    text = manifest.read_text(encoding="utf-8")
    assert "alice" not in text
    cleaned = json.loads(text)
    assert cleaned["arm.3dxml"]["source"].endswith("\\arm.SLDPRT")
    # the cache still knows the untextured mesh's configuration; the mesh
    # whose texture path was masked is refused and exported again
    assert mesh._cache_holds_config(str(meshes), str(plain), "Default")
    assert mesh._cache_holds_config(str(meshes), str(textured), "Default")
    assert not mesh._cache_textures_unchanged(str(meshes), str(textured))
    assert mesh._cache_textures_unchanged(str(meshes), str(plain))


# ---------------------------------------------------------------- .3dxml

MANIFEST = (b'<?xml version="1.0" encoding="UTF-8"?><Manifest><Root>NameSetTree.3dxml'
            b"</Root><Date>2026-01-01</Date></Manifest>")
TREE = (b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<Model_3dxml xmlns="http://www.3ds.com/xsd/3DXML" '
        b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><Header>'
        b"<SchemaVersion>4.2</SchemaVersion><Title>arm_1</Title><Author>alice</Author>"
        b"<Generator>SOLIDWORKS 2024</Generator><Created>2026-01-01</Created></Header>"
        b'<ProductStructure root="1"><Reference3D xsi:type="Reference3DType" id="1" '
        b'name="arm" source="C:\\Users\\alice\\proj\\cad\\arm.SLDPRT"/>'
        b'<ReferenceRep xsi:type="ReferenceRepType" id="2" format="TESSELLATED" '
        b'associatedFile="urn:3DXML:TessPart_2.3DRep" version="1.2"/>'
        b'<InstanceRep xsi:type="InstanceRepType" id="3"><IsAggregatedBy>1'
        b"</IsAggregatedBy><IsInstanceOf>2</IsInstanceOf></InstanceRep>"
        b"</ProductStructure></Model_3dxml>")
# a tetrahedron, in the layout SolidWorks writes
TESS = (b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<XMLRepresentation version="1.2" xmlns="http://www.3ds.com/xsd/3DXML" '
        b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        b'<Root xsi:type="BagRepType"><Rep xsi:type="PolygonalRepType"><Faces>'
        b'<Face triangles="0 2 1 0 1 3 0 3 2 1 2 3"/></Faces><VertexBuffer>'
        b"<Positions>0 0 0,10 0 0,0 10 0,0 0 10</Positions>"
        b"<Normals>-1 -1 -1,1 0 0,0 1 0,0 0 1</Normals></VertexBuffer>"
        b"</Rep></Root></XMLRepresentation>")
ENTRIES = [("TessPart_2.3DRep", TESS, (2026, 1, 1, 0, 0, 0)),
           ("Manifest.xml", MANIFEST, (2012, 7, 10, 22, 0, 0)),
           ("NameSetTree.3dxml", TREE, (2026, 1, 1, 12, 30, 0))]


@pytest.fixture
def archive():
    """A small .3dxml whose header names its exporter, as SolidWorks writes."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, data, when in ENTRIES:
            info = zipfile.ZipInfo(name, when)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data, compresslevel=9)
    return out.getvalue()


def test_archive_check_reports_author_and_path(archive):
    findings = m.scan_archive(archive)
    got = {(f.kind, f.name, f.value) for f in findings if f.personal}
    assert got == {("property", "author", "alice"),
                   ("path", "absolute path", "C:\\Users\\alice\\proj\\cad\\arm.SLDPRT"),
                   ("account", "account in a path", "alice")}
    dates = {f.value for f in findings if f.kind == "date"}
    assert dates == {"2026-01-01"}


def test_archive_clean_masks_and_keeps_the_rest(archive):
    cleaned, changed = m.clean_archive(archive)
    assert changed == ["NameSetTree.3dxml"]
    assert not [f for f in m.scan_archive(cleaned) if f.personal]
    with zipfile.ZipFile(io.BytesIO(archive)) as a, \
            zipfile.ZipFile(io.BytesIO(cleaned)) as b:
        before, after = a.infolist(), b.infolist()
        assert [(i.filename, i.date_time, i.compress_type, i.flag_bits) for i in after] \
            == [(i.filename, i.date_time, i.compress_type, i.flag_bits) for i in before]
        tree = b.read("NameSetTree.3dxml")
    assert b"alice" not in tree and len(tree) == len(TREE)
    assert b"<Author>_____</Author>" in tree
    assert b"C:\\_____\\_____\\____\\___\\arm.SLDPRT" in tree
    assert b"<Created>2026-01-01</Created>" in tree
    # the geometry entry is the same compressed bytes, not just the same data
    packed = {e.name: e.packed for e in m.read_archive(cleaned)[0]}
    original = {e.name: e.packed for e in m.read_archive(archive)[0]}
    assert packed["TessPart_2.3DRep"] == original["TessPart_2.3DRep"]
    assert packed["Manifest.xml"] == original["Manifest.xml"]
    # clean again: nothing left to do
    assert m.clean_archive(cleaned) == (cleaned, [])


def test_archive_clean_loads_as_the_same_mesh(tmp_path, archive):
    pytest.importorskip("trimesh")
    from sw2robot.exporter.ros_export import _load_mesh_metres

    src, dst = tmp_path / "arm.3dxml", tmp_path / "arm_clean.3dxml"
    src.write_bytes(archive)
    dst.write_bytes(m.clean_archive(archive)[0])
    a, b = _load_mesh_metres(str(src)), _load_mesh_metres(str(dst))
    assert len(a.faces) == 4
    np.testing.assert_array_equal(a.vertices, b.vertices)
    np.testing.assert_array_equal(a.faces, b.faces)


def test_cli_picks_up_meshes_in_a_folder(tmp_path, archive):
    meshes = tmp_path / "pkg" / "meshes"
    meshes.mkdir(parents=True)
    (meshes / "arm.3dxml").write_bytes(archive)
    assert m.collect([str(tmp_path / "pkg")]) == [str(meshes / "arm.3dxml")]
    assert m.main(["check", str(tmp_path / "pkg")]) == 1
    assert m.main(["clean", str(tmp_path / "pkg"), "--in-place"]) == 0
    assert m.main(["check", str(tmp_path / "pkg")]) == 0


def test_unreadable_archive_is_an_error_not_clean(tmp_path):
    (tmp_path / "x.3dxml").write_bytes(b"not a zip" * 10)
    report = m.check([str(tmp_path)])
    assert not report["ok"] and "error" in report["files"][0]
    with pytest.raises(ValueError):
        m.clean_archive(b"not a zip" * 10)


def test_archive_terms_never_touch_numbers(archive):
    """Vertex lists are numbers only: a term is looked for in names, not there."""
    cleaned, changed = m.clean_archive(archive, terms=["10", "arm"])
    assert "TessPart_2.3DRep" not in changed
    with zipfile.ZipFile(io.BytesIO(cleaned)) as z:
        assert z.read("TessPart_2.3DRep") == TESS
        assert b'name="___"' in z.read("NameSetTree.3dxml")


def test_archive_name_in_a_file_name_is_masked(archive):
    """The path mask keeps file names; the account in one is masked as a name."""
    tree = TREE.replace(b"cad\\arm.SLDPRT", b"cad\\alice_arm.SLDPRT")
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(archive)) as src, zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            data = tree if info.filename == "NameSetTree.3dxml" else src.read(info)
            dst.writestr(info, data, compresslevel=9)
    cleaned, _ = m.clean_archive(out.getvalue())
    with zipfile.ZipFile(io.BytesIO(cleaned)) as z:
        assert b"alice" not in z.read("NameSetTree.3dxml")
        assert b"C:\\_____\\_____\\____\\___\\______arm.SLDPRT" in z.read("NameSetTree.3dxml")


@pytest.mark.parametrize("in_place", [False, True])
def test_a_term_is_masked_in_file_names_as_graph_json_names_them(
        tmp_path, archive, in_place):
    """graph.json's mesh_file loses the term, so the mesh file has to: the
    cleaned package must still find each mesh."""
    import json

    pkg = tmp_path / "pkg"
    (pkg / "meshes").mkdir(parents=True)
    (pkg / "meshes" / "lid_kx7_2.3dxml").write_bytes(archive)
    (pkg / "graph.json").write_text(json.dumps(
        {"components": [{"mesh_file": "meshes\\lid_kx7_2.3dxml"}]}),
        encoding="utf-8")
    out = pkg if in_place else tmp_path / "out"
    where = ["--in-place"] if in_place else ["-o", str(out)]
    assert m.main(["clean", str(pkg), *where, "--term", "kx7"]) == 0
    graph = json.loads((out / "graph.json").read_text(encoding="utf-8"))
    name = graph["components"][0]["mesh_file"].split("\\")[-1]
    assert name == "lid_____2.3dxml"
    assert sorted(p.name for p in (out / "meshes").iterdir()) == [name]


def test_two_files_one_masked_name_are_refused(tmp_path, archive):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "a_kx7.3dxml").write_bytes(archive)
    (pkg / "a____.3dxml").write_bytes(archive)
    out = tmp_path / "out"
    assert m.main(["clean", str(pkg), "-o", str(out), "--term", "kx7"]) == 1
    assert not out.exists()
