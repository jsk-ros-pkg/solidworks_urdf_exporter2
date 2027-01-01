"""Personal metadata inside SOLIDWORKS files: find it, and mask it.

A ``.SLDPRT`` / ``.SLDASM`` / ``.SLDDRW`` saved by SOLIDWORKS 2015 or later
is a ZIP archive in disguise: after an 8-byte prefix come ZIP local entries
whose signatures are replaced and whose names are nibble-swapped, each one
raw-deflate compressed, and a central directory at the end.  Because
everything is compressed, ``grep`` over the file finds nothing, yet the
streams carry:

* who saved it: ``docProps/core.xml`` ``lastModifiedBy``, the
  ``SW-Last Saved By`` / ``SW-Author`` summary fields in
  ``docProps/ISolidWorksInformation.xml``, and the same name in binary
  streams -- the Windows account name;
* where it was saved: ``SW-Folder Name``, and absolute paths in binary
  streams -- an assembly records every referenced part as
  ``C:\\Users\\<account>\\...``, and ``_MO_VERSION_*/Biography`` keeps the
  folders of EARLIER saves, other people's machines included.  Re-saving in
  SolidWorks does not clear that history; it only appends to it;
* the summary fields (title, subject, comments, keywords) and the
  user-defined custom properties (company name, ...);
* when: created / last-saved dates and the total editing time (reported,
  not masked).

``sw2robot-scrub check`` reports them; ``sw2robot-scrub clean`` writes
copies with them masked, without SolidWorks.  The same goes for an
extracted ``graph.json``, which records the absolute path of the assembly
and of every part file it read, for ``meshes/cache_manifest.json``, which
records the part file (and texture images) each cached mesh came from, and
for the ``.3dxml`` meshes an extract writes to ``meshes/``.

The mesh cache reads only a manifest record's configuration and its texture
images' mtimes, so a cleaned manifest still lets an untextured mesh be
reused; a mesh whose texture image paths were masked no longer matches its
record and is exported again on the next extract (slower, never stale).

A ``.3dxml`` is a plain ZIP of XML files.  SolidWorks writes the Windows
account of whoever exported it into the ``<Header><Author>`` of the root
structure file (``SW2URDF_3DXML_AUTHOR`` at extract time replaces it; a
mesh written without it keeps the account).  In the XML entries ``check``
reports ``<Author>``, absolute paths and ``--term`` / account names found
in text and attribute values (never in all-numeric ones, which is what the
geometry is made of), and the ``<Created>`` / manifest ``<Date>`` dates;
``clean`` masks all but the dates the same way, and rewrites the archive
with every entry's name, order, timestamp, flags and compression method
kept.  Entries that do not change -- the tessellated geometry, textures --
keep their compressed bytes as they are; non-XML entries (texture images)
are neither read nor changed.

Each local entry is the ZIP header from its version field on::

    14 00 06 00 08 00   version 20, flags 6, method 8 (deflate)
    u16 u16             time, date
    u32                 CRC-32 of the DECOMPRESSED stream
    u32 u32             compressed size, decompressed size
    u16 u16             name length, extra length; then the name, nibble-swapped
    ...                 raw deflate data

An entry is accepted only when it inflates to the stated size with a
matching CRC, so central-directory entries (which start with the same six
bytes) are never mis-read as data.

Masking never changes a stream's length: every masked byte range becomes
the same number of ``_`` (two bytes per character in UTF-16), so lengths
recorded inside SolidWorks' binary structures stay right.  The stream is
recompressed and padded to its original compressed size, so no offset in
the file moves; only the CRC in the entry and in its central-directory
record is rewritten.  What is masked is decided by position, not by a
blind search-and-replace, because a short string can occur by chance in
geometry data:

* every absolute path (outside the Windows / SOLIDWORKS install folders):
  its folders are masked, its drive, separators and file name kept.
  SolidWorks still finds an assembly's parts -- it looks in the
  assembly's own folder when the recorded path does not exist;
* the values of the summary fields and of the user-defined properties;
* the name in ``lastModifiedBy`` / ``Last Saved By`` / ``Author`` and any
  ``--term``: in the XML streams as text, elsewhere only as a UTF-16
  string of 3 or more characters.

A ``--term`` is masked in the cleaned files' names too, as it is in the
names ``graph.json`` and the assemblies refer to them by, so a cleaned
package still finds its meshes and parts.

Verified on SOLIDWORKS 2024 with parts and assemblies of up to 94
components: masked copies open with the same errors and warnings as the
originals, rebuild, resolve every component and save again.  The format is
not documented by Dassault; it was learnt from files written by SOLIDWORKS
2023-2024.  A file whose streams cannot all be rewritten is left alone and
reported, never half-cleaned.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import struct
import sys
import zipfile
import zlib
from collections import Counter
from dataclasses import asdict, dataclass

MARKER = b"\x14\x00\x06\x00\x08\x00"
LOCAL = struct.Struct("<HHIIIHH")  # time, date, crc, csize, usize, nlen, xlen
SUFFIXES = (".sldprt", ".sldasm", ".slddrw")
#: Extracted files that record CAD paths, picked up when a folder is given.
GRAPH_FILES = ("graph.json", "cache_manifest.json")
#: Mesh archives an extract writes to ``meshes/``: plain ZIPs of XML files.
ARCHIVE_SUFFIXES = (".3dxml",)
NOTHING_FOUND = "no SOLIDWORKS, .3dxml or graph.json files found"
MASK = "_"
#: Install / system folders every file mentions; not personal.
SYSTEM_PATH = re.compile(
    r"^(?:[A-Za-z]:\\(?:Program Files|ProgramData|Windows|PROGRA~))", re.I)
#: Path characters: printable, not one Windows forbids in a name.
_PATH_CHAR = re.compile(r"[^\x00-\x1f\"<>|*?\ufffd]")
#: Where a path in a binary stream ends: after a file extension, or else
#: after the last ASCII run of its last folder -- the bytes that follow are
#: the next field and decode as anything.
PATH_WITH_FILE = re.compile(
    r"^.*?\.(?:sld(?:prt|asm|drw|mat|lfp|blk|clr|std|dwg|reg)|prtdot|asmdot|"
    r"drwdot|prtprp|asmprp|drwprp|p2m|step?|stp|igs|iges|x_[tb]|stl|3dxml|"
    r"png|jpe?g|bmp|txt|csv|xlsx?|btl|dll|exe)", re.I)
#: A folder or file name as people write them: what a binary stream's
#: ASCII path must be made of, so that bytes of geometry data which happen
#: to spell ``D:\H`` are not taken (and masked) for a path.
_PLAIN_COMPONENT = re.compile(r"^[A-Za-z0-9 ._\-()~$&#@+,=\[\]{}']+$")
USER_DIR = re.compile(r"^[A-Za-z]:\\(?:Users|Documents and Settings)\\([^\\]+)",
                      re.I)
#: Account folders that name no person.
GENERIC_ACCOUNTS = {"public", "default", "all users", "temp", "default user"}
SUMMARY_FIELDS = {
    "SW-Author": "author",
    "SW-Last Saved By": "last saved by",
    "SW-Folder Name": "folder",
    "SW-Title": "title",
    "SW-Subject": "subject",
    "SW-Comments": "comments",
    "SW-Keywords": "keywords",
}
DATE_FIELDS = ("SW-Created Date", "SW-Last Saved Date")
PEOPLE_FIELDS = ("author", "last saved by", "creator", "lastModifiedBy")


# ---------------------------------------------------------------- container

@dataclass
class Entry:
    """One stream of the container.

    Attributes
    ----------
    name : str
    header : int
        Offset of the entry's ``MARKER``.
    body : int
        Offset of its compressed data.
    packed : int
        Compressed size.
    data : bytes
        Decompressed stream.
    """

    name: str
    header: int
    body: int
    packed: int
    data: bytes


def _unswap(raw: bytes) -> bytes:
    return bytes(((c << 4) & 0xF0) | (c >> 4) for c in raw)


def read_entries(blob: bytes) -> list[Entry]:
    """Every valid local entry of a SOLIDWORKS file, in file order."""
    entries = []
    pos = 0
    while True:
        start = blob.find(MARKER, pos)
        if start < 0 or start + len(MARKER) + LOCAL.size > len(blob):
            return entries
        _, _, crc, packed, size, nlen, xlen = LOCAL.unpack_from(
            blob, start + len(MARKER))
        name_at = start + len(MARKER) + LOCAL.size
        body = name_at + nlen + xlen
        data = None
        if body + packed <= len(blob):
            try:
                data = zlib.decompress(blob[body:body + packed], -15)
            except zlib.error:
                data = None
        if data is not None and len(data) == size and zlib.crc32(data) == crc:
            name = _unswap(blob[name_at:name_at + nlen]).decode("latin-1")
            entries.append(Entry(name, start, body, packed, data))
            pos = body + packed
        else:
            pos = start + 1


def _central_records(blob: bytes, entries: list[Entry]) -> dict[int, list[int]]:
    """Central-directory records of each entry, as offsets of their MARKER.

    A central record holds its entry's local-header offset (relative to an
    unknown base) 36 bytes after its MARKER; the base is found as the shift
    that maps the most records onto valid entries.
    """
    headers = {e.header for e in entries}
    candidates = []
    pos = 0
    while True:
        at = blob.find(MARKER, pos)
        if at < 0:
            break
        if at not in headers and at + 40 <= len(blob):
            (local,) = struct.unpack_from("<I", blob, at + 36)
            candidates.append((at, local))
        pos = at + 1
    shifts = Counter(h - local for at, local in candidates for h in headers
                     if 0 <= h - local < 64)
    if not shifts:
        return {}
    shift = shifts.most_common(1)[0][0]
    records: dict[int, list[int]] = {}
    for at, local in candidates:
        if local + shift in headers:
            records.setdefault(local + shift, []).append(at)
    return records


def _deflate_to(raw: bytes, size: int) -> bytes | None:
    """Raw deflate of ``raw`` padded to exactly ``size`` bytes, if it fits."""
    for level in (9, 8, 7, 6, 5, 4, 3, 2, 1):
        for strategy in (zlib.Z_DEFAULT_STRATEGY, zlib.Z_FILTERED):
            comp = zlib.compressobj(level, zlib.DEFLATED, -15, 9, strategy)
            out = comp.compress(raw) + comp.flush()
            if len(out) <= size:
                return out + b"\x00" * (size - len(out))
    return None


# ---------------------------------------------------------------- spans

@dataclass
class Span:
    """A byte range of a stream holding one piece of metadata.

    Attributes
    ----------
    start, end : int
        Byte offsets in the decompressed stream.
    encoding : str
        ``utf-8`` or ``utf-16-le``.
    kind : str
        ``path``, ``property``, ``custom-property``, ``name`` or ``date``.
    name : str
        What it is, e.g. ``last saved by``.
    text : str
        The decoded value.
    """

    start: int
    end: int
    encoding: str
    kind: str
    name: str
    text: str


def _trim_path(raw: str) -> str:
    match = PATH_WITH_FILE.match(raw)
    if match:
        return match.group(0)
    head, sep, tail = raw.rpartition("\\")
    ascii_run = re.match(r"[\x20-\x7e]*", tail).group(0)
    return (head + sep + ascii_run).rstrip(" .")


def _utf16_paths(data: bytes):
    """``(start, end, text)`` of each UTF-16-LE Windows path in ``data``."""
    for match in re.finditer(rb"(?:[A-Za-z]\x00:\x00\\\x00|\\\x00\\\x00)", data):
        start = match.start()
        chars = []
        at = start
        while at + 1 < len(data):
            unit = data[at] | (data[at + 1] << 8)
            char = chr(unit)
            if 0xD800 <= unit <= 0xDFFF or not _PATH_CHAR.match(char):
                break
            chars.append(char)
            at += 2
        text = _trim_path("".join(chars))
        if len(text) > 3 and _named_path(text):
            yield start, start + 2 * len(text), text


#: A path component in any script, made of characters names are made of.
_NAME_COMPONENT = re.compile(r"^[\w .\-()~$&#@+,=\[\]{}'!]+$")


def _named_path(text: str) -> bool:
    """Two or more separators and only name characters between them."""
    body = text[2:] if text.startswith("\\\\") else text[3:]
    parts = [p for p in body.split("\\") if p]
    return (text.count("\\") >= 2 and bool(parts)
            and all(_NAME_COMPONENT.match(p) for p in parts))


def _plain_path(text: str) -> bool:
    """A drive path of 3+ components, each made of ordinary name characters."""
    parts = text[3:].rstrip("\\").split("\\")
    return (re.match(r"^[A-Za-z]:\\", text) is not None and len(parts) >= 3
            and all(_PLAIN_COMPONENT.match(p) for p in parts))


def _utf8_paths(data: bytes, strict: bool = False):
    """``(start, end, text)`` of each UTF-8 / ASCII Windows path in ``data``.

    ``strict`` (for binary streams) accepts only :func:`_plain_path` paths.
    """
    for match in re.finditer(rb"(?:[A-Za-z]:\\|\\\\)(?=[^\x00-\x1f])", data):
        start = match.start()
        end = start
        while end < len(data) and data[end] >= 0x20 and data[end] not in b'"<>|*?':
            end += 1
        text = _trim_path(data[start:end].decode("utf-8", "ignore"))
        if len(text) > 3 and (not strict or _plain_path(text)):
            yield start, start + len(text.encode("utf-8")), text


#: Property value types that hold text. Only these are reported and masked:
#: a number, a date or a flag names nobody, and a mask in its place is not
#: a value of its type -- SolidWorks then refuses the whole file (a vendor
#: part's ``<vt:i4>27</vt:i4>`` ParasolidId, masked to ``__``, would not
#: open, error 2097152).
TEXT_TYPES = (b"lpstr", b"lpwstr", b"bstr")


def _xml_spans(name: str, data: bytes):
    """Spans of the summary / custom-property values in a docProps stream."""
    if name == "docProps/core.xml":
        for tag in ("creator", "lastModifiedBy"):
            for m in re.finditer(rb"<\w+:%s>([^<]*)<" % tag.encode(), data):
                yield Span(m.start(1), m.end(1), "utf-8", "property", tag,
                           m.group(1).decode("utf-8", "replace"))
    elif name == "docProps/ISolidWorksInformation.xml":
        for m in re.finditer(
                rb'<property name="([^"]*)" pid="\d+"[^>]*><vt:(\w+)>([^<]*)<', data):
            key = m.group(1).decode("utf-8", "replace")
            value = m.group(3).decode("utf-8", "replace")
            if key in SUMMARY_FIELDS and m.group(2) in TEXT_TYPES:
                yield Span(m.start(3), m.end(3), "utf-8", "property",
                           SUMMARY_FIELDS[key], value)
            elif key in DATE_FIELDS:
                yield Span(m.start(3), m.end(3), "utf-8", "date",
                           key[3:].lower(), value)
    elif name == "docProps/custom.xml":
        section = re.search(rb'name="UserDefinedProperties".*?</propertySection>',
                            data, re.S)
        if section:
            base = section.start()
            # each property's value, and its evaluated copy under <FPVals>
            for prop in re.finditer(rb'<property name="([^"]+)".*?</property>',
                                    section.group(0), re.S):
                key = prop.group(1).decode("utf-8", "replace")
                for m in re.finditer(rb"<vt:(\w+)>([^<]*)<", prop.group(0)):
                    if m.group(1) not in TEXT_TYPES:
                        continue
                    start = base + prop.start() + m.start(2)
                    yield Span(start, start + len(m.group(2)), "utf-8",
                               "custom-property", key,
                               m.group(2).decode("utf-8", "replace"))
    elif name == "docProps/app.xml":
        m = re.search(rb"<TotalTime>(\d+)</TotalTime>", data)
        if m:
            yield Span(m.start(1), m.end(1), "utf-8", "date", "editing minutes",
                       m.group(1).decode())


def _is_xml(name: str) -> bool:
    return name.endswith(".xml") or name.startswith("swXmlContents/")


def _mfc_string(value: str) -> bytes:
    """``value`` as an MFC ``CString`` is serialised: FF FE FF, length, UTF-16."""
    size = len(value)
    prefix = bytes([size]) if size < 0xFF else b"\xff" + struct.pack("<H", size)
    return b"\xff\xfe\xff" + prefix + value.encode("utf-16-le")


def stream_spans(name: str, data: bytes, names=(), customs=()) -> list[Span]:
    """Every metadata span of one stream.

    Parameters
    ----------
    name : str
        The stream's name.
    data : bytes
        Its decompressed content.
    names : iterable of str
        People's names (and ``--term`` strings) to find as text: in XML
        streams as UTF-8, elsewhere as UTF-16 of 3 or more characters.
    customs : iterable of str
        Custom-property values, found in ``Contents/CMgr`` -- where
        SolidWorks keeps its own copy -- as whole serialised strings only,
        so the same text elsewhere (a material called ``ABS``) is left.
    """
    spans = list(_xml_spans(name, data))
    if name == "Contents/CMgr":
        for value in customs:
            needle = _mfc_string(value)
            at = data.find(needle)
            while at >= 0:
                chars = at + len(needle) - 2 * len(value)
                spans.append(Span(chars, at + len(needle), "utf-16-le",
                                  "custom-property", "custom property", value))
                at = data.find(needle, at + 1)
    for start, end, text in _utf16_paths(data):
        if not SYSTEM_PATH.match(text):
            spans.append(Span(start, end, "utf-16-le", "path", "absolute path", text))
    for start, end, text in _utf8_paths(data, strict=not _is_xml(name)):
        if not SYSTEM_PATH.match(text):
            spans.append(Span(start, end, "utf-8", "path", "absolute path", text))
    for person in names:
        if _is_xml(name):
            needles = [(person.encode("utf-8"), "utf-8")]
        elif len(person) >= 3:
            needles = [(person.encode("utf-16-le"), "utf-16-le")]
        else:
            needles = []
        for needle, encoding in needles:
            at = data.find(needle)
            while at >= 0:
                spans.append(Span(at, at + len(needle), encoding, "name",
                                  "name", person))
                at = data.find(needle, at + 1)
    return spans


def custom_values(entries: list[Entry]) -> set[str]:
    """The values of the user-defined custom properties."""
    return {span.text for entry in entries if entry.name == "docProps/custom.xml"
            for span in _xml_spans(entry.name, entry.data)
            if span.kind == "custom-property" and span.text.strip(MASK)}


def people_in(entries: list[Entry]) -> set[str]:
    """Names from the who-saved-it fields and from ``Users\\<name>`` paths."""
    found = set()
    for entry in entries:
        for span in stream_spans(entry.name, entry.data):
            if span.kind == "property" and span.name in PEOPLE_FIELDS and span.text:
                found.add(span.text)
            if span.kind == "path":
                user = USER_DIR.match(span.text)
                if user and user.group(1).lower() not in GENERIC_ACCOUNTS:
                    found.add(user.group(1))
    return {n for n in found if n.strip(MASK)}


# ---------------------------------------------------------------- check

@dataclass
class Finding:
    """One piece of metadata found in a file.

    Attributes
    ----------
    kind : str
        ``property``, ``custom-property``, ``path``, ``account``, ``name``
        or ``date``.
    personal : bool
        Whether it identifies a person, a machine or a place (dates do not).
    stream : str
    name : str
    value : str
    """

    kind: str
    personal: bool
    stream: str
    name: str
    value: str


def _masked(text: str) -> bool:
    """True when nothing but masks, separators and the drive is left."""
    return not re.sub(r"^[A-Za-z]:|[\\_ ]", "", text)


def scan_entries(entries: list[Entry], terms=()) -> list[Finding]:
    """Findings in the streams of one file; see :func:`scan_file`."""
    names = sorted(people_in(entries) | {t for t in terms if t})
    customs = sorted(custom_values(entries))
    return _findings((entry.name, stream_spans(entry.name, entry.data, names, customs))
                     for entry in entries)


def _findings(spans_by_stream) -> list[Finding]:
    """Findings from ``(stream name, spans)`` pairs, each reported once.

    Parameters
    ----------
    spans_by_stream : iterable of (str, list of Span)

    Returns
    -------
    list of Finding
        Masked values (all ``_``, or a path with only its drive, separators
        and file name left) are not reported.
    """
    findings, seen = [], set()

    def add(kind, personal, stream, name, value):
        key = (kind, name, value)
        if value and key not in seen:
            seen.add(key)
            findings.append(Finding(kind, personal, stream, name, value))

    for stream, spans in spans_by_stream:
        for span in spans:
            if span.kind == "date":
                add("date", False, stream, span.name, span.text)
                continue
            if span.kind == "path":
                text = span.text
                if PATH_WITH_FILE.match(text):
                    text = text.rsplit("\\", 1)[0] + "\\"
                if _masked(text):
                    continue
                add("path", True, stream, "absolute path", span.text)
                user = USER_DIR.match(span.text)
                if user and user.group(1).strip(MASK):
                    add("account", True, stream, "account in a path",
                        user.group(1))
                continue
            if span.name == "folder" and _masked(span.text):
                continue
            if span.text.strip(MASK + " "):
                add(span.kind, True, stream, span.name, span.text)
    return findings


def scan_file(path: str, terms=()) -> list[Finding]:
    """Metadata in one SOLIDWORKS file.

    Raises
    ------
    ValueError
        If no valid stream is found -- not a SOLIDWORKS 2015+ file, or a
        layout this reader does not know.  Reported, never skipped, so a
        file that could not be read is not taken for a clean one.
    """
    with open(path, "rb") as f:
        entries = read_entries(f.read())
    if not entries:
        raise ValueError(f"{path}: no readable SOLIDWORKS streams")
    return scan_entries(entries, terms)


# ---------------------------------------------------------------- graph.json


def _strings(node):
    """Every string in a parsed JSON document, object keys included (the
    mesh cache manifest keys texture images by their absolute path)."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


def _string_paths(text: str):
    """The personal absolute paths inside one JSON string value."""
    for start, end, path in _utf8_paths(text.encode("utf-8")):
        if not SYSTEM_PATH.match(path):
            yield start, end, path


def _graph_masks(document, terms=()) -> dict:
    """``{original string: masked string}`` for a parsed ``graph.json``.

    Raises
    ------
    ValueError
        If two different strings would become the same: ``graph.json``
        compares part paths to find instances of one part file, so a mask
        that merged two of them would change the robot.
    """
    masks = {}
    for text in set(_strings(document)):
        raw = text.encode("utf-8")
        out, at = bytearray(), 0
        for start, end, path in _string_paths(text):
            out += raw[at:start] + _mask_bytes(
                Span(start, end, "utf-8", "path", "absolute path", path))
            at = end
        new = (bytes(out) + raw[at:]).decode("utf-8")
        for term in terms:
            if term:
                new = new.replace(term, MASK * len(term))
        if new != text:
            masks[text] = new
    merged = {}
    for old, new in masks.items():
        merged.setdefault(new, set()).add(old)
    for text in set(_strings(document)) - set(masks):
        if text in merged:
            merged[text].add(text)
    clashes = {new: olds for new, olds in merged.items() if len(olds) > 1}
    if clashes:
        new, olds = next(iter(clashes.items()))
        raise ValueError(f"masking would make {sorted(olds)} all read {new!r}")
    return masks


def scan_graph(path: str, terms=()) -> list[Finding]:
    """Personal paths and ``terms`` in an extracted ``graph.json``.

    Raises
    ------
    ValueError
        If the file is not JSON.
    """
    with open(path, encoding="utf-8") as f:
        document = json.load(f)
    findings, seen = [], set()

    def add(kind, name, value):
        if (kind, value) not in seen:
            seen.add((kind, value))
            findings.append(Finding(kind, True, os.path.basename(path),
                                    name, value))

    for text in _strings(document):
        for _start, _end, found in _string_paths(text):
            folder = found.rsplit("\\", 1)[0] + "\\" if PATH_WITH_FILE.match(found) \
                else found
            if _masked(folder):
                continue
            add("path", "absolute path", found)
            user = USER_DIR.match(found)
            if user and user.group(1).strip(MASK):
                add("account", "account in a path", user.group(1))
        for term in terms:
            if term and term in text:
                add("name", "term", term)
    return findings


def clean_graph(text: str, terms=()) -> tuple[str, int]:
    """``graph.json`` text with its personal paths masked, and how many
    strings changed.  Paths keep their drive and file name, and the text
    keeps its layout: only the masked characters change."""
    masks = _graph_masks(json.loads(text), terms)
    for old in sorted(masks, key=len, reverse=True):
        text = text.replace(json.dumps(old, ensure_ascii=False)[1:-1],
                            json.dumps(masks[old], ensure_ascii=False)[1:-1])
    return text, len(masks)


def _is_graph(path: str) -> bool:
    return path.lower().endswith(".json")


# ---------------------------------------------------------------- clean

def _mask_bytes(span: Span) -> bytes:
    """Replacement for a span: same byte length, personal parts masked."""
    if span.kind == "path":
        text = span.text
        keep_file = bool(PATH_WITH_FILE.match(text))
        if text.startswith("\\\\"):
            prefix, rest = "\\\\", text[2:]
        else:
            prefix, rest = text[:3], text[3:]
        parts = rest.split("\\")
        last = len(parts) - 1
        out = [p if (i == last and keep_file) else "".join(
            MASK if ch != " " else " " for ch in p) for i, p in enumerate(parts)]
        masked = prefix + "\\".join(out)
    else:
        masked = None
    if span.encoding == "utf-16-le":
        if masked is None:
            masked = MASK * ((span.end - span.start) // 2)
        return masked.encode("utf-16-le")
    if masked is None:
        return MASK.encode() * (span.end - span.start)
    # keep the UTF-8 byte length: a masked multi-byte character becomes one
    # mask per byte, a kept one stays as it is
    raw = bytearray()
    for orig, new in zip(span.text, masked):
        width = len(orig.encode("utf-8"))
        raw += orig.encode("utf-8") if orig == new else MASK.encode() * width
    return bytes(raw)


def clean_blob(blob: bytes, terms=(), keep_custom: bool = False):
    """Masked copy of a SOLIDWORKS file.

    Parameters
    ----------
    blob : bytes
        The file.
    terms : iterable of str
        Extra strings to mask (see :func:`stream_spans` for where).
    keep_custom : bool
        Leave the user-defined properties as they are.

    Returns
    -------
    bytes
        The masked file, the same size as ``blob``.
    list of str
        Names of the streams that changed.

    Raises
    ------
    ValueError
        If the file cannot be read, a changed stream no longer fits its
        compressed size, or the result does not read back -- nothing is
        returned half-cleaned.
    """
    entries = read_entries(blob)
    if not entries:
        raise ValueError("no readable SOLIDWORKS streams")
    names = sorted(people_in(entries) | {t for t in terms if t})
    customs = [] if keep_custom else sorted(custom_values(entries))
    central = _central_records(blob, entries)
    out = bytearray(blob)
    changed = []
    for entry in entries:
        data = bytearray(entry.data)
        for span in stream_spans(entry.name, entry.data, names, customs):
            if span.kind == "date" or (keep_custom and span.kind == "custom-property"):
                continue
            new = _mask_bytes(span)
            if len(new) != span.end - span.start:
                raise ValueError(f"{entry.name}: mask changed a length")
            data[span.start:span.end] = new
        if bytes(data) == entry.data:
            continue
        packed = _deflate_to(bytes(data), entry.packed)
        if packed is None:
            raise ValueError(f"{entry.name}: masked stream no longer fits")
        if entry.header not in central:
            raise ValueError(f"{entry.name}: no central-directory record found")
        out[entry.body:entry.body + entry.packed] = packed
        crc = zlib.crc32(bytes(data))
        struct.pack_into("<I", out, entry.header + len(MARKER) + 4, crc)
        for record in central[entry.header]:
            struct.pack_into("<I", out, record + len(MARKER) + 4, crc)
        changed.append(entry.name)
    if len(read_entries(bytes(out))) != len(entries):
        raise ValueError("the masked file does not read back")
    return bytes(out), changed


# ---------------------------------------------------------------- .3dxml

ZIP_LOCAL = b"PK\x03\x04"
ZIP_CENTRAL = b"PK\x01\x02"
ZIP_END = b"PK\x05\x06"
#: signature, version, flags, method, time, date, crc, csize, usize,
#: name length, extra length
ZIP_LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")
#: signature, made by, version, flags, method, time, date, crc, csize,
#: usize, name / extra / comment length, disk, internal and external
#: attributes, local-header offset
ZIP_CENTRAL_HEADER = struct.Struct("<4sHHHHHHIIIHHHHHII")
#: signature, disk, central-directory disk, records here, records,
#: central-directory size and offset, comment length
ZIP_END_RECORD = struct.Struct("<4sHHHHIIH")
#: Byte offsets of the CRC-32 (sizes follow it) in a local / central header,
#: and of the local-header offset in a central header.
ZIP_LOCAL_CRC_AT = 14
ZIP_CENTRAL_CRC_AT = 16
ZIP_CENTRAL_LOCAL_AT = 42
#: End-record offsets of the central-directory size and offset.
ZIP_END_SIZE_AT = 12
ZIP_END_OFFSET_AT = 16
ZIP_STORED, ZIP_DEFLATED = 0, 8
ZIP_FLAG_ENCRYPTED = 0x1
ZIP_FLAG_DESCRIPTOR = 0x8
#: Deflate level for each value of general-purpose flag bits 1-2 (APPNOTE
#: 4.4.4: normal, maximum, fast, super fast), so a re-compressed entry asks
#: for the effort its flags still declare.
ZIP_DEFLATE_LEVELS = {0: 6, 1: 9, 2: 1, 3: 1}
#: A 32-bit field at this value means the real one is in a ZIP64 record.
ZIP64_MARK = 0xFFFFFFFF
#: Entries of a 3DXML that are XML text and so are scanned; the rest
#: (texture images) are left as they are.
ARCHIVE_XML_ENTRIES = (".xml", ".3dxml", ".3drep")
#: ``<Header>`` fields of a 3DXML entry: who exported it, and when.
ARCHIVE_PEOPLE = {"Author": "author"}
ARCHIVE_DATES = {"Created": "created"}
_ARCHIVE_HEADER = re.compile(rb"<Header>.*?</Header>", re.S)
_ARCHIVE_FIELD = re.compile(rb"<(\w+)>([^<]*)</\1>")
_MANIFEST_DATE = re.compile(rb"<Date>([^<]*)</Date>")
#: Text between tags and attribute values: where a name can be written.
_XML_VALUE = re.compile(rb'>([^<]+)<|="([^"]*)"')
#: Values made only of numbers (vertex, normal and index lists).
_NUMERIC_VALUE = re.compile(rb"^[\s0-9eE+\-.,;\[\]]*$")


@dataclass
class Member:
    """One entry of a ZIP archive (a ``.3dxml``).

    Attributes
    ----------
    name : str
    local : int
        Offset of its local header.
    central : int
        Offset of its central-directory record.
    flags, method : int
        General-purpose flags and compression method.
    packed : bytes
        The compressed data as stored.
    data : bytes
        The decompressed data.
    """

    name: str
    local: int
    central: int
    flags: int
    method: int
    packed: bytes
    data: bytes


def _inflate(method: int, packed: bytes) -> bytes:
    if method == ZIP_STORED:
        return packed
    return zlib.decompress(packed, -15)


def _deflate(method: int, flags: int, data: bytes) -> bytes:
    if method == ZIP_STORED:
        return data
    level = ZIP_DEFLATE_LEVELS[(flags >> 1) & 0x3]
    comp = zlib.compressobj(level, zlib.DEFLATED, -15)
    return comp.compress(data) + comp.flush()


def read_archive(blob: bytes) -> tuple[list[Member], int]:
    """The entries of a ZIP archive, in central-directory order.

    Parameters
    ----------
    blob : bytes
        The archive.

    Returns
    -------
    list of Member
    int
        Offset of the end-of-central-directory record.

    Raises
    ------
    ValueError
        If ``blob`` is not a single-disk ZIP of stored / deflated,
        unencrypted entries without data descriptors or ZIP64 records, or
        an entry does not inflate to its stated size and CRC.  Such an
        archive is reported, never taken for a clean one.
    """
    end = blob.rfind(ZIP_END)
    if end < 0 or end + ZIP_END_RECORD.size > len(blob):
        raise ValueError("not a ZIP archive")
    _, disk, cd_disk, here, count, _, cd_at, _ = ZIP_END_RECORD.unpack_from(blob, end)
    if disk or cd_disk or here != count or cd_at == ZIP64_MARK:
        raise ValueError("multi-disk or ZIP64 archives are not supported")
    members = []
    at = cd_at
    for _ in range(count):
        if blob[at:at + len(ZIP_CENTRAL)] != ZIP_CENTRAL:
            raise ValueError(f"no central-directory record at {at}")
        (_, _, _, flags, method, _, _, crc, packed, size, nlen, xlen, clen,
         _, _, _, local) = ZIP_CENTRAL_HEADER.unpack_from(blob, at)
        name = blob[at + ZIP_CENTRAL_HEADER.size:
                    at + ZIP_CENTRAL_HEADER.size + nlen].decode("utf-8", "replace")
        if flags & (ZIP_FLAG_ENCRYPTED | ZIP_FLAG_DESCRIPTOR):
            raise ValueError(f"{name}: encrypted or data-descriptor entries "
                             "are not supported")
        if method not in (ZIP_STORED, ZIP_DEFLATED):
            raise ValueError(f"{name}: compression method {method} is not supported")
        if ZIP64_MARK in (packed, size, local):
            raise ValueError(f"{name}: ZIP64 entries are not supported")
        if blob[local:local + len(ZIP_LOCAL)] != ZIP_LOCAL:
            raise ValueError(f"{name}: no local header at {local}")
        lnlen, lxlen = ZIP_LOCAL_HEADER.unpack_from(blob, local)[-2:]
        body = local + ZIP_LOCAL_HEADER.size + lnlen + lxlen
        raw = blob[body:body + packed]
        try:
            data = _inflate(method, raw)
        except zlib.error as exc:
            raise ValueError(f"{name}: {exc}") from exc
        if len(data) != size or zlib.crc32(data) != crc:
            raise ValueError(f"{name}: size or CRC does not match")
        members.append(Member(name, local, at, flags, method, raw, data))
        at += ZIP_CENTRAL_HEADER.size + nlen + xlen + clen
    if not members:
        raise ValueError("empty ZIP archive")
    return members, end


def _is_archive_xml(name: str) -> bool:
    return name.lower().endswith(ARCHIVE_XML_ENTRIES)


def archive_spans(name: str, data: bytes, names=()) -> list[Span]:
    """Every metadata span of one entry of a ``.3dxml``.

    Parameters
    ----------
    name : str
        The entry's name; only XML entries are scanned.
    data : bytes
        Its content.
    names : iterable of str
        People's names (and ``--term`` strings), found as UTF-8 in text and
        attribute values that are not all-numeric -- so geometry, which is
        numbers only, is never touched.

    Returns
    -------
    list of Span
        ``<Author>`` as ``property`` ``author``; ``<Created>`` and the
        manifest's ``<Date>`` as ``date``; absolute paths; names.
    """
    if not _is_archive_xml(name):
        return []
    spans = []
    header = _ARCHIVE_HEADER.search(data)
    if header:
        for m in _ARCHIVE_FIELD.finditer(header.group(0)):
            tag = m.group(1).decode("ascii")
            kind = ("property" if tag in ARCHIVE_PEOPLE
                    else "date" if tag in ARCHIVE_DATES else None)
            if kind is None:
                continue
            label = ARCHIVE_PEOPLE.get(tag) or ARCHIVE_DATES[tag]
            start = header.start() + m.start(2)
            spans.append(Span(start, start + len(m.group(2)), "utf-8", kind,
                              label, m.group(2).decode("utf-8", "replace")))
    if name == "Manifest.xml":
        for m in _MANIFEST_DATE.finditer(data):
            spans.append(Span(m.start(1), m.end(1), "utf-8", "date", "date",
                              m.group(1).decode("utf-8", "replace")))
    for start, end, text in _utf8_paths(data):
        if not SYSTEM_PATH.match(text):
            spans.append(Span(start, end, "utf-8", "path", "absolute path", text))
    needles = [(person, person.encode("utf-8")) for person in names if person]
    if needles:
        for m in _XML_VALUE.finditer(data):
            group = 1 if m.group(1) is not None else 2
            value = m.group(group)
            if _NUMERIC_VALUE.match(value):
                continue
            for person, needle in needles:
                at = value.find(needle)
                while at >= 0:
                    start = m.start(group) + at
                    spans.append(Span(start, start + len(needle), "utf-8",
                                      "name", "name", person))
                    at = value.find(needle, at + 1)
    return spans


def archive_people(members: list[Member]) -> set[str]:
    """Names from ``<Author>`` and from ``Users\\<name>`` paths."""
    found = set()
    for member in members:
        for span in archive_spans(member.name, member.data):
            if span.kind == "property" and span.name in PEOPLE_FIELDS:
                found.add(span.text)
            if span.kind == "path":
                user = USER_DIR.match(span.text)
                if user and user.group(1).lower() not in GENERIC_ACCOUNTS:
                    found.add(user.group(1))
    return {n for n in found if n.strip(MASK + " ")}


def scan_archive(blob: bytes, terms=()) -> list[Finding]:
    """Metadata in one ``.3dxml``.

    Raises
    ------
    ValueError
        If the archive cannot be read (see :func:`read_archive`).
    """
    members, _ = read_archive(blob)
    people = archive_people(members)
    names = sorted(people | {t for t in terms if t})
    findings = _findings((m.name, archive_spans(m.name, m.data, names))
                         for m in members)
    # an author or account is reported once as such, not again as a name
    # each place it occurs (all of them are masked by clean_archive)
    return [f for f in findings if not (f.kind == "name" and f.value in people)]


def clean_archive(blob: bytes, terms=()):
    """Masked copy of a ``.3dxml``.

    Parameters
    ----------
    blob : bytes
        The archive.
    terms : iterable of str
        Extra strings to mask (see :func:`archive_spans` for where).

    Returns
    -------
    bytes
        The masked archive; ``blob`` itself when nothing was found.  Entry
        names, order, timestamps, flags and compression methods are kept,
        and every unchanged entry keeps its compressed bytes.
    list of str
        Names of the entries that changed.

    Raises
    ------
    ValueError
        If the archive cannot be read, or the rewritten one does not read
        back with the same entries -- nothing is returned half-cleaned.
    """
    members, end = read_archive(blob)
    names = sorted(archive_people(members) | {t for t in terms if t})
    new_data = {}
    for member in members:
        data = bytearray(member.data)
        for span in archive_spans(member.name, member.data, names):
            if span.kind == "date":
                continue
            new = _mask_bytes(span)
            if len(new) != span.end - span.start:
                raise ValueError(f"{member.name}: mask changed a length")
            data[span.start:span.end] = new
        if bytes(data) != member.data:
            new_data[member.local] = bytes(data)
    if not new_data:
        return blob, []
    out = _rewrite_archive(blob, members, end, new_data)
    cleaned, _ = read_archive(out)
    if [m.name for m in cleaned] != [m.name for m in members]:
        raise ValueError("the masked archive does not read back")
    with zipfile.ZipFile(io.BytesIO(out)) as check_zip:
        bad = check_zip.testzip()
    if bad is not None:
        raise ValueError(f"the masked archive fails its CRC check at {bad}")
    return out, [m.name for m in members if m.local in new_data]


def _rewrite_archive(blob: bytes, members: list[Member], end: int,
                     new_data: dict[int, bytes]) -> bytes:
    """``blob`` with the entries at the local offsets in ``new_data`` replaced.

    Every header is copied byte for byte; only the CRC, the sizes and the
    offsets that the new data moves are rewritten.

    Raises
    ------
    ValueError
        If there are bytes before, between or after the entries that this
        rewrite would not carry over.
    """
    by_local = sorted(members, key=lambda m: m.local)
    _, _, _, _, _, cd_size, cd_at, _ = ZIP_END_RECORD.unpack_from(blob, end)
    out = bytearray()
    moved = {}
    expected = 0
    for member in by_local:
        if member.local != expected:
            raise ValueError(f"{member.name}: unexpected bytes before its entry")
        lnlen, lxlen = ZIP_LOCAL_HEADER.unpack_from(blob, member.local)[-2:]
        head_end = member.local + ZIP_LOCAL_HEADER.size + lnlen + lxlen
        header = bytearray(blob[member.local:head_end])
        packed = member.packed
        if member.local in new_data:
            data = new_data[member.local]
            packed = _deflate(member.method, member.flags, data)
            struct.pack_into("<III", header, ZIP_LOCAL_CRC_AT,
                             zlib.crc32(data), len(packed), len(data))
        moved[member.local] = (len(out), packed)
        out += header + packed
        expected = head_end + len(member.packed)
    if expected != cd_at or cd_at + cd_size != end:
        raise ValueError("unexpected bytes around the central directory")
    new_cd_at = len(out)
    for member in members:
        nlen, xlen, clen = ZIP_CENTRAL_HEADER.unpack_from(blob, member.central)[10:13]
        record = bytearray(blob[member.central:member.central
                                + ZIP_CENTRAL_HEADER.size + nlen + xlen + clen])
        local, packed = moved[member.local]
        if member.local in new_data:
            data = new_data[member.local]
            struct.pack_into("<III", record, ZIP_CENTRAL_CRC_AT,
                             zlib.crc32(data), len(packed), len(data))
        struct.pack_into("<I", record, ZIP_CENTRAL_LOCAL_AT, local)
        out += record
    tail = bytearray(blob[end:])
    struct.pack_into("<II", tail, ZIP_END_SIZE_AT, len(out) - new_cd_at, new_cd_at)
    return bytes(out + tail)


def _is_archive(path: str) -> bool:
    return path.lower().endswith(ARCHIVE_SUFFIXES)


# ---------------------------------------------------------------- CLI

def collect(paths) -> list[str]:
    """The SOLIDWORKS files, ``.3dxml`` meshes and ``GRAPH_FILES``
    (``graph.json``, ``cache_manifest.json``) among ``paths``, walking
    folders."""
    files = []
    for path in paths:
        if os.path.isdir(path):
            for root, _, names in os.walk(path):
                files.extend(os.path.join(root, n) for n in sorted(names)
                             if (n.lower().endswith(SUFFIXES + ARCHIVE_SUFFIXES)
                                 or n in GRAPH_FILES)
                             and not n.startswith("~$"))
        else:
            files.append(path)
    return files


def check(paths, terms=()) -> dict:
    """Scan files and folders.

    Returns
    -------
    dict
        ``files`` (per-file findings or error), ``accounts`` (every person
        or account named) and ``ok`` (no personal finding, no unreadable
        file).
    """
    report = {"files": [], "accounts": set(), "ok": True}
    for path in collect(paths):
        try:
            if _is_graph(path):
                findings = scan_graph(path, terms)
            elif _is_archive(path):
                with open(path, "rb") as f:
                    findings = scan_archive(f.read(), terms)
            else:
                findings = scan_file(path, terms)
        except (OSError, ValueError) as exc:
            report["files"].append({"file": path, "error": str(exc)})
            report["ok"] = False
            continue
        for f in findings:
            if f.kind == "account" or (f.kind == "property" and f.name in PEOPLE_FIELDS):
                report["accounts"].add(f.value)
        if any(f.personal for f in findings):
            report["ok"] = False
        report["files"].append({"file": path, "findings": [asdict(f) for f in findings]})
    return report


def format_report(report: dict) -> str:
    lines = []
    for entry in report["files"]:
        if entry.get("error"):
            lines.append(f"{entry['file']}: ERROR {entry['error']}")
            continue
        personal = [f for f in entry["findings"] if f["personal"]]
        lines.append(f"{entry['file']}: {len(personal)} personal, "
                     f"{len(entry['findings']) - len(personal)} other")
        for f in entry["findings"]:
            mark = "!" if f["personal"] else " "
            lines.append(f"  {mark} {f['kind']:<15} {f['name']}: {f['value']}"
                         f"  [{f['stream']}]")
    accounts = sorted(report["accounts"])
    lines.append(f"{len(report['files'])} file(s); people/accounts named: "
                 f"{', '.join(accounts) if accounts else 'none'}; "
                 f"{'CLEAN' if report['ok'] else 'PERSONAL METADATA FOUND'}")
    return "\n".join(lines)


def masked_name(rel: str, terms=()) -> str:
    """``rel`` (a relative path) with each ``terms`` string masked in its
    folder and file names, as the files' contents and ``graph.json`` name
    them once cleaned."""
    parts = rel.replace("\\", "/").split("/")
    for term in terms:
        if term:
            parts = [x.replace(term, MASK * len(term)) for x in parts]
    return os.path.join(*parts)


def _clean_targets(files, args) -> dict:
    """``{file: cleaned copy's path}``.

    Raises
    ------
    ValueError
        If two files would get one name.
    """
    roots = [os.path.abspath(p) for p in args.paths]
    targets = {}
    for path in files:
        if args.in_place:
            folder, name = os.path.split(path)
            targets[path] = os.path.join(folder, masked_name(name, args.term))
        else:
            base = next((r for r in roots if os.path.abspath(path).startswith(r + os.sep)), None)
            rel = os.path.relpath(path, base) if base else os.path.basename(path)
            targets[path] = os.path.join(args.output,
                                         masked_name(rel, args.term))
    seen = {}
    for path, target in targets.items():
        key = os.path.normcase(os.path.abspath(target))
        if key in seen:
            raise ValueError(f"{seen[key]} and {path} would both be "
                             f"written as {target}")
        seen[key] = path
    if args.in_place:
        for path, target in targets.items():
            if target != path and os.path.exists(target):
                raise ValueError(f"{path} would be renamed to {target}, "
                                 "which exists")
    return targets


def _put_cleaned(path, target, data, changed, in_place):
    """Put the cleaned ``data`` of ``path`` in place at ``target``; return
    whether that worked, after printing why not.

    The file is written beside ``target`` and replaces it only when whole
    (:func:`~sw2robot._cached_file.replace_file`), so a write that fails
    (a full disk) leaves the user's original as it was.  In place, the new
    file keeps the original's mode, and a file in which nothing is masked
    and whose name stays is not written at all."""
    from sw2robot._cached_file import replace_file, write_bytes

    if in_place and not changed and os.path.abspath(target) == \
            os.path.abspath(path):
        return True

    def write(tmp):
        write_bytes(tmp, data)
        if in_place:
            shutil.copymode(path, tmp)

    try:
        replace_file(os.path.abspath(target), write)
    except OSError as exc:
        print(f"{path}: NOT CLEANED: could not write {target} ({exc!r}); "
              f"{path} is unchanged")
        return False
    if target != path and in_place:
        os.remove(path)
    return True


def _clean_command(args) -> int:
    files = collect(args.paths)
    if not files:
        print(NOTHING_FOUND, file=sys.stderr)
        return 2
    try:
        targets = _clean_targets(files, args)
    except ValueError as exc:
        print(f"NOT CLEANED: {exc}", file=sys.stderr)
        return 1
    status = 0
    for path in files:
        target = targets[path]
        if _is_graph(path):
            try:
                with open(path, encoding="utf-8", newline="") as f:
                    text, changed = clean_graph(f.read(), args.term)
            except (OSError, ValueError) as exc:
                print(f"{path}: NOT CLEANED: {exc}")
                status = 1
                continue
            if not _put_cleaned(path, target, text.encode("utf-8"),
                                changed, args.in_place):
                status = 1
                continue
            left = [x for x in scan_graph(target, args.term) if x.personal]
            print(f"{path} -> {target}: {changed} string(s) masked"
                  + (f", {len(left)} finding(s) left" if left else ""))
            if left:
                status = 1
            continue
        try:
            with open(path, "rb") as f:
                blob = f.read()
            if _is_archive(path):
                cleaned, changed = clean_archive(blob, args.term)
            else:
                cleaned, changed = clean_blob(blob, args.term, args.keep_custom)
        except (OSError, ValueError) as exc:
            print(f"{path}: NOT CLEANED: {exc}")
            status = 1
            continue
        if not _put_cleaned(path, target, cleaned, changed, args.in_place):
            status = 1
            continue
        found = (scan_archive(cleaned, args.term) if _is_archive(path)
                 else scan_entries(read_entries(cleaned), args.term))
        left = [f for f in found if f.personal
                and not (args.keep_custom and f.kind == "custom-property")]
        unit = "entry(ies)" if _is_archive(path) else "stream(s)"
        print(f"{path} -> {target}: {len(changed)} {unit} masked"
              + (f", {len(left)} finding(s) left" if left else ""))
        for f in left:
            print(f"    ! {f.kind} {f.name}: {f.value}  [{f.stream}]")
        if left:
            status = 1
    return status


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    chk = sub.add_parser("check", help="report personal metadata")
    chk.add_argument("paths", nargs="+", help="files or folders")
    chk.add_argument("--term", action="append", default=[],
                     help="also look for this string (repeatable)")
    chk.add_argument("--json", action="store_true", help="print JSON")
    cln = sub.add_parser("clean", help="write copies with it masked")
    cln.add_argument("paths", nargs="+", help="files or folders")
    where = cln.add_mutually_exclusive_group(required=True)
    where.add_argument("-o", "--output", help="folder for the cleaned copies")
    where.add_argument("--in-place", action="store_true",
                       help="overwrite the files themselves")
    cln.add_argument("--term", action="append", default=[],
                     help="also mask this string, in the files and their names (repeatable)")
    cln.add_argument("--keep-custom", action="store_true",
                     help="leave the user-defined properties as they are")
    args = ap.parse_args(argv)
    if args.command == "clean":
        return _clean_command(args)
    report = check(args.paths, args.term)
    if not report["files"]:
        print(NOTHING_FOUND, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({**report, "accounts": sorted(report["accounts"])},
                         indent=2, ensure_ascii=False))
    else:
        print(format_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
