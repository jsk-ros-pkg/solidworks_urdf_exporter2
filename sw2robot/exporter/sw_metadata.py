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
and of every part file it read.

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

Verified on SOLIDWORKS 2024 with parts and assemblies of up to 94
components: masked copies open with the same errors and warnings as the
originals, rebuild, resolve every component and save again.  The format is
not documented by Dassault; it was learnt from files written by SOLIDWORKS
2023-2024.  A file whose streams cannot all be rewritten is left alone and
reported, never half-cleaned.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import zlib
from collections import Counter
from dataclasses import asdict, dataclass

MARKER = b"\x14\x00\x06\x00\x08\x00"
LOCAL = struct.Struct("<HHIIIHH")  # time, date, crc, csize, usize, nlen, xlen
SUFFIXES = (".sldprt", ".sldasm", ".slddrw")
#: Extracted files that record CAD paths, picked up when a folder is given.
GRAPH_FILES = ("graph.json",)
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
    findings, seen = [], set()

    def add(kind, personal, stream, name, value):
        key = (kind, name, value)
        if value and key not in seen:
            seen.add(key)
            findings.append(Finding(kind, personal, stream, name, value))

    for entry in entries:
        for span in stream_spans(entry.name, entry.data, names, customs):
            if span.kind == "date":
                add("date", False, entry.name, span.name, span.text)
                continue
            if span.kind == "path":
                text = span.text
                if PATH_WITH_FILE.match(text):
                    text = text.rsplit("\\", 1)[0] + "\\"
                if _masked(text):
                    continue
                add("path", True, entry.name, "absolute path", span.text)
                user = USER_DIR.match(span.text)
                if user and user.group(1).strip(MASK):
                    add("account", True, entry.name, "account in a path",
                        user.group(1))
                continue
            if span.name == "folder" and _masked(span.text):
                continue
            if span.text.strip(MASK + " "):
                add(span.kind, True, entry.name, span.name, span.text)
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
    """Every string value in a parsed JSON document."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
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
            findings.append(Finding(kind, True, "graph.json", name, value))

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


# ---------------------------------------------------------------- CLI

def collect(paths) -> list[str]:
    """The SOLIDWORKS files and ``graph.json`` files among ``paths``,
    walking folders."""
    files = []
    for path in paths:
        if os.path.isdir(path):
            for root, _, names in os.walk(path):
                files.extend(os.path.join(root, n) for n in sorted(names)
                             if (n.lower().endswith(SUFFIXES) or n in GRAPH_FILES)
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
            findings = (scan_graph(path, terms) if _is_graph(path)
                        else scan_file(path, terms))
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


def _clean_command(args) -> int:
    files = collect(args.paths)
    if not files:
        print("no SOLIDWORKS or graph.json files found", file=sys.stderr)
        return 2
    roots = [os.path.abspath(p) for p in args.paths]
    status = 0
    for path in files:
        if args.in_place:
            target = path
        else:
            base = next((r for r in roots if os.path.abspath(path).startswith(r + os.sep)), None)
            rel = os.path.relpath(path, base) if base else os.path.basename(path)
            target = os.path.join(args.output, rel)
        if _is_graph(path):
            try:
                with open(path, encoding="utf-8", newline="") as f:
                    text, changed = clean_graph(f.read(), args.term)
            except (OSError, ValueError) as exc:
                print(f"{path}: NOT CLEANED: {exc}")
                status = 1
                continue
            os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
            with open(target, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            left = [x for x in scan_graph(target, args.term) if x.personal]
            print(f"{path} -> {target}: {changed} string(s) masked"
                  + (f", {len(left)} finding(s) left" if left else ""))
            if left:
                status = 1
            continue
        try:
            with open(path, "rb") as f:
                blob = f.read()
            cleaned, changed = clean_blob(blob, args.term, args.keep_custom)
        except (OSError, ValueError) as exc:
            print(f"{path}: NOT CLEANED: {exc}")
            status = 1
            continue
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        with open(target, "wb") as f:
            f.write(cleaned)
        left = [f for f in scan_entries(read_entries(cleaned), args.term) if f.personal
                and not (args.keep_custom and f.kind == "custom-property")]
        print(f"{path} -> {target}: {len(changed)} stream(s) masked"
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
                     help="also mask this string (repeatable)")
    cln.add_argument("--keep-custom", action="store_true",
                     help="leave the user-defined properties as they are")
    args = ap.parse_args(argv)
    if args.command == "clean":
        return _clean_command(args)
    report = check(args.paths, args.term)
    if not report["files"]:
        print("no SOLIDWORKS or graph.json files found", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({**report, "accounts": sorted(report["accounts"])},
                         indent=2, ensure_ascii=False))
    else:
        print(format_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
