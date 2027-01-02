"""Reads from a live SolidWorks that failed, kept with what was read.

Reading an assembly asks SolidWorks thousands of small questions, one part at
a time.  When one that the robot depends on fails (a mass, a material, a
mirror source, where a component sits, a mate), the run goes on without that
value -- stopping would lose every other part -- but the robot is then wrong
or incomplete, so the user must hear of it.  A line per part would bury the
rest of the log, so each such handler calls :func:`record`, and

- the run (:func:`collecting`, opened by an extraction) tells them once at its
  end, by kind and count with a few part names, on the console and in the log
  of the editor's job.  When the run ends with an exception, what was collected
  until then is told too: it may explain why it stopped;
- the extraction keeps them in ``graph.json`` (:func:`collected`; the field is
  written only when there are any);
- every build of that package puts them into its build report
  (:func:`report_in_build`), so whoever opens the package later, or on another
  computer, sees them too.

A SolidWorks that died is not a failed read: :func:`record` hands the
exception to :func:`~sw2robot.exporter.swcom.raise_if_dead` first, which
stops the run.

A question whose failure is an ordinary answer (a member this SolidWorks
version does not have, a component suppressed on purpose) is not recorded
here; a component returned as suppressed because its file is missing or
broken is (:mod:`.dropped`).

A part that gets no mesh is recorded here too, by the mesh export, with why
(:data:`GEOMETRY`).  Which parts of a package have no mesh, and why, is
decided by :func:`parts_without_geometry` alone, from the package: the end of
an extraction (:func:`geometry_lines`) and every build
(:func:`report_geometry_in_build`) ask it, so they tell the same.
"""
from __future__ import annotations

import collections
import contextlib
import contextvars
import logging
from typing import NamedTuple

from .state import ReadFailure

log = logging.getLogger(__name__)

#: the kinds of failed read: (what was being done, what it leaves wrong)
MASS = ("reading mass properties", "the mass falls back to an estimate")
MATERIAL = ("reading the material", "its name or density is missing")
APPEARANCE = ("reading the appearance", "the part is drawn without its finish")
PLACEMENT = ("reading the placement", "the part may sit in the wrong place")
MIRROR = ("mirror check", "a mirrored part may keep a wrong mass")
FRAMES = ("reading coordinate systems and reference axes",
          "its frames and axes are missing")
RESOLVE = ("resolving a component", "it may be missing or hollow")
#: a component SolidWorks returned as suppressed because its file is
#: missing or broken (:mod:`.dropped`); the robot is written without it
MISSING_FILE = ("finding a component's file",
                "the robot is written without it; put it back beside the "
                "assembly or suppress it on purpose, then extract again")
BROKEN_FILE = ("reading a component's file",
               "the robot is written without it; repair or replace the "
               "file, or suppress it on purpose, then extract again")
#: a member of a mate, pattern or component that the uninterpreted CAD
#: record (:mod:`.modelparts.cad_record`) could not read; no build reads it
CAD_RECORD = ("recording what SolidWorks holds",
              "that value is null in graph.json's CAD record")
#: whether a mate is suppressed (``IFeature.IsSuppressed``) could not be
#: read (:class:`~.modelparts.com_parts.MateSuppression`)
MATE_SUPPRESSION = ("reading whether a mate is suppressed",
                    "the mate is read as not suppressed")

#: the name each kind has in ``graph.json`` (:class:`~.state.ReadFailure`)
KINDS = {"mass": MASS, "material": MATERIAL, "appearance": APPEARANCE,
         "placement": PLACEMENT, "mirror": MIRROR, "frame": FRAMES,
         "component": RESOLVE, "missing_file": MISSING_FILE,
         "broken_file": BROKEN_FILE, "cad_record": CAD_RECORD,
         "mate_suppression": MATE_SUPPRESSION}

#: why a part has no mesh: (what was being done, what it means or what to
#: do, why in a few words, whether the user is warned).  The mesh export
#: records the first four (:func:`record`, with the part file);
#: :func:`parts_without_geometry` decides LEFT_OUT and UNKNOWN.
PART_FILE = ("finding the part file",
             "put the file beside the assembly and extract again",
             "its file was not found", True)
PART_OPEN = ("opening the part",
             "open it in SolidWorks to see why, and extract again",
             "SolidWorks could not open it", True)
MESH_EXPORT = ("exporting the mesh", "the export of it wrote no usable mesh",
               "the mesh export failed", True)
NO_SOLID = ("exporting the mesh", "there is nothing to draw",
            "it has no solid body", False)
LEFT_OUT = ("building", "frame_only, mass_only, exclude or hidden",
            "left out on purpose", False)
UNKNOWN = ("exporting the mesh", "extract again to see why",
           "the reason is not recorded", True)

#: the name each recorded reason has in ``graph.json``
GEOMETRY = {"part_file": PART_FILE, "part_open": PART_OPEN,
            "mesh_export": MESH_EXPORT, "no_solid": NO_SOLID}

#: how many part names a summary line shows for one kind
SHOWN_NAMES = 5

_open: contextvars.ContextVar[collections.OrderedDict | None] = \
    contextvars.ContextVar("sw2robot_read_failures", default=None)


def _why(exc, detail):
    if detail and exc is not None:
        return f"{detail} ({exc!r})"
    return detail or repr(exc)


def _warns(kind):
    return kind[3] if len(kind) > 3 else True


def record(kind, part, exc=None, detail=None):
    """Note that reading ``kind`` of ``part`` failed, and go on.

    Parameters
    ----------
    kind : str
        One of the kinds above (:data:`MASS`, :data:`PLACEMENT`, ...):
        ``(step, consequence)``.
    part : str or None
        The component or file it was read for (a path is shown by its name).
        For a reason of :data:`GEOMETRY` the part file's whole path, kept
        so: :func:`parts_without_geometry` finds the parts by it.
    exc : BaseException, optional
        What the read raised.  A dead SolidWorks raises
        :class:`~sw2robot.exporter.swcom.SolidWorksDied` from here.
    detail : str, optional
        What SolidWorks answered when it raised nothing (``"SolidWorks gave
        no transform"``).

    Outside a :func:`collecting` block (sw2robot used as a library), the
    failure is logged at once.
    """
    if exc is not None:
        from .swcom import raise_if_dead
        raise_if_dead(exc, kind[0], part)
    if not part:
        name = "?"
    elif kind in GEOMETRY.values():
        name = str(part)
    else:
        name = _file_name(part)
    why = _why(exc, detail)
    seen = _open.get()
    if seen is None:
        if _warns(kind):
            log.warning("WARN: %s of %s failed: %s; %s", kind[0], name, why,
                        kind[1])
        else:
            log.info("%s of %s: %s; %s", kind[0], name, why, kind[1])
        return
    seen.setdefault(kind, []).append((name, why))


def _file_name(path):
    """The name of the file ``path`` (a Windows path too, on any system)."""
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


def _shown(names):
    """``names`` (each once, in order) for a line: the first few, then how
    many more."""
    names = list(dict.fromkeys(names))
    more = f" and {len(names) - SHOWN_NAMES} more" \
        if len(names) > SHOWN_NAMES else ""
    return ", ".join(names[:SHOWN_NAMES]) + more


def summary(failures):
    """The lines telling ``failures`` (``{kind: [(part, why)]}``): one per
    kind, with its count, a few part names and the first reason."""
    return [f"{kind[0]} failed {len(items)} time(s), on "
            f"{_shown(n for n, _ in items)}; {kind[1]} "
            f"(first: {items[0][1]})"
            for kind, items in failures.items()]


def _tell(failures, tell):
    # a part without a mesh is told from the package, once it is written
    # (parts_without_geometry), with the parts no failure was recorded for
    failures = {k: v for k, v in failures.items()
                if k not in GEOMETRY.values()}
    if not failures:
        return
    count = sum(len(v) for v in failures.values())
    lines = [f"WARN: {count} read(s) from SolidWorks failed; the robot may "
             "be wrong or incomplete where they are:",
             *(f"  {line}" for line in summary(failures))]
    for line in lines:
        if tell is None:
            log.warning("%s", line)
        else:
            tell(line)


@contextlib.contextmanager
def collecting(tell=None):
    """Collect the failures :func:`record` notes in this block and tell them
    once when it ends, also when it ends with an exception (which then goes
    on unchanged).  A block inside another adds to the outer one, which
    tells them.  Yields the ``{kind: [(part, why)]}`` collected.

    Parameters
    ----------
    tell : callable, optional
        Given each line (an extraction's own ``_say``, which the console and
        the editor's job log both get); logged as warnings when omitted.
    """
    outer = _open.get()
    if outer is not None:
        yield outer
        return
    failures = collections.OrderedDict()
    token = _open.set(failures)
    try:
        yield failures
    finally:
        _open.reset(token)
        _tell(failures, tell)


def as_states(failures):
    """``{kind: [(part, why)]}`` as the list ``graph.json`` keeps."""
    names = {kind: name for name, kind in {**KINDS, **GEOMETRY}.items()}
    return [ReadFailure(kind=names[kind], part=part, error=why)
            for kind, items in failures.items() for part, why in items]


def collected():
    """What the open :func:`collecting` block has so far, as the list
    ``graph.json`` keeps; empty outside one."""
    return as_states(_open.get() or {})


def report_in_build(graph):
    """Put the failed reads ``graph`` was extracted with into the open build
    report, by kind like the end of the extraction told them."""
    from . import report

    failures = collections.OrderedDict()
    for f in graph.read_failures:
        if f.kind in GEOMETRY:
            continue        # report_geometry_in_build tells these
        # a kind of a newer sw2robot is shown by its name
        kind = KINDS.get(f.kind, (f"reading {f.kind}",
                                  "the robot may be wrong or incomplete there"))
        failures.setdefault(kind, []).append((f.part or "?", f.error))
    for line in summary(failures):
        report.note("cad", f"SolidWorks: {line}")


class MeshlessPart(NamedTuple):
    """A part of the package with no mesh (:func:`parts_without_geometry`)."""

    path: str           #: its full instance path (``"leg-1/bolt-1"``)
    file: str | None    #: the part file a reason was recorded for
    has_mass: bool      #: whether SolidWorks gave its mass


def parts_without_geometry(graph, exempt=()):
    """The parts of ``graph`` that have no mesh, by why.

    A part is an instance with a part file and no parts of its own (a
    sub-assembly whose file was not found counts as one); it has a mesh when
    its record names one.  So a package whose meshes were deleted from disk
    to save space is not taken for one whose export failed.

    Parameters
    ----------
    graph : GraphState or dict
        The package's graph (``graph.json`` loaded either way).
    exempt : collection of str
        Instance paths left out on purpose by the build
        (:func:`~.export.dropped_geometry_exempt`): they and every part below
        them are :data:`LEFT_OUT`, as is a hidden one.

    Returns
    -------
    dict
        ``{reason: [MeshlessPart]}``, a reason being :data:`LEFT_OUT`, one
        the mesh export recorded for the part's file (:data:`GEOMETRY`), or
        :data:`UNKNOWN` when none was recorded (a package extracted before
        the reasons were kept).  Parts are counted by their full instance
        path: one name in two sub-assemblies is two parts.
    """
    from .instance_tree import InstanceTree, _field

    exempt = set(exempt)
    recorded = {}
    for f in _field(graph, "read_failures", ()):
        reason = GEOMETRY.get(_field(f, "kind"))
        if reason is not None and _field(f, "part"):
            recorded[_field(f, "part")] = reason
    found = collections.OrderedDict()
    for node in InstanceTree(graph):
        rec = node.record
        part_path = _field(rec, "part_path")
        if node.children or not part_path or _field(rec, "mesh_file"):
            continue
        up = node
        while up is not None and up.path not in exempt:
            up = up.parent
        if node.effective_hidden or up is not None:
            reason = LEFT_OUT
        else:
            reason = recorded.get(part_path, UNKNOWN)
        found.setdefault(reason, []).append(MeshlessPart(
            node.path, part_path if reason in recorded.values() else None,
            _field(rec, "sw_mass") is not None))
    return found


def geometry_lines(parts, unknown=None):
    """The lines telling ``parts`` (:func:`parts_without_geometry`): one per
    reason, with its count, a few part names, and what the URDF does with
    their mass.

    Parameters
    ----------
    parts : dict
        ``{reason: [MeshlessPart]}``.
    unknown : str, optional
        What to say for :data:`UNKNOWN` instead of its own advice (``"the
        log above says why"`` at the end of the extraction).

    Returns
    -------
    list of (str, bool)
        Each line and whether it warns.
    """
    from .mass_model import PLACEHOLDER_INERTIAL

    lines = []
    for reason, items in parts.items():
        why, then = reason[2], reason[1]
        if reason is UNKNOWN and unknown:
            then = unknown
        if reason is PART_FILE:
            why += f" ({_shown(_file_name(p.file) for p in items)})"
        line = (f"{len(items)} part(s) have no mesh, {why}: "
                f"{_shown(p.path for p in items)}; {then}")
        if reason is not LEFT_OUT:
            weighed = sum(p.has_mass for p in items)
            if weighed == len(items):
                line += "; the URDF takes their mass from SolidWorks"
            else:
                line += (f"; SolidWorks gave no mass for {len(items) - weighed}"
                         f" of them, so the URDF gives each a placeholder of "
                         f"{PLACEHOLDER_INERTIAL['mass']} kg unless the "
                         "joint config's masses: sets it")
        lines.append((line, _warns(reason)))
    return lines


def report_geometry_in_build(graph, exempt=()):
    """Put the parts of ``graph`` without a mesh into the open build report
    (those that warn) and on the console (the others), like the end of the
    extraction told them (:func:`parts_without_geometry`)."""
    from . import report

    for line, warns in geometry_lines(parts_without_geometry(graph, exempt)):
        if warns:
            report.note("cad", line)
        else:
            print(f"      {line}")


def component_world(ct, part):
    """The 4x4 transform SolidWorks holds for the component ``ct``, or None
    after recording (:data:`PLACEMENT`) why it could not be read.

    The caller skips a component that is not in the robot (suppressed)
    before asking; for every other one a missing transform is a failure."""
    from .geometry import transform_to_matrix
    from .swcom import is_com

    try:
        td = ct.Transform2
        if callable(td) and not is_com(td):
            td = td()
    except Exception as e:      # COM errors of any kind; record sorts dead out
        record(PLACEMENT, part, e)
        return None
    if td is None:
        record(PLACEMENT, part, detail="SolidWorks gave no transform")
        return None
    try:
        return transform_to_matrix(td.ArrayData)
    except Exception as e:      # ArrayData is a COM read too
        record(PLACEMENT, part, e, "SolidWorks gave an unreadable transform")
        return None
