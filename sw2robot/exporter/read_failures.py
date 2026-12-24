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
version does not have, a suppressed component) is not recorded here.
"""
from __future__ import annotations

import collections
import contextlib
import contextvars
import logging
import os

from .state import ReadFailure

log = logging.getLogger(__name__)

#: the kinds of failed read: (what was being done, what it leaves wrong)
MASS = ("reading mass properties", "the mass falls back to an estimate")
MATERIAL = ("reading the material", "its name or density is missing")
APPEARANCE = ("reading the appearance", "the part is drawn without its finish")
PLACEMENT = ("reading the placement", "the part may sit in the wrong place")
MIRROR = ("mirror check", "a mirrored part may keep a wrong mass")
FRAMES = ("reading coordinate systems", "its frames are missing")
RESOLVE = ("resolving a component", "it may be missing or hollow")

#: the name each kind has in ``graph.json`` (:class:`~.state.ReadFailure`)
KINDS = {"mass": MASS, "material": MATERIAL, "appearance": APPEARANCE,
         "placement": PLACEMENT, "mirror": MIRROR, "frame": FRAMES,
         "component": RESOLVE}

#: how many part names a summary line shows for one kind
SHOWN_NAMES = 5

_open: contextvars.ContextVar[collections.OrderedDict | None] = \
    contextvars.ContextVar("sw2robot_read_failures", default=None)


def _why(exc, detail):
    if detail and exc is not None:
        return f"{detail} ({exc!r})"
    return detail or repr(exc)


def record(kind, part, exc=None, detail=None):
    """Note that reading ``kind`` of ``part`` failed, and go on.

    Parameters
    ----------
    kind : str
        One of the kinds above (:data:`MASS`, :data:`PLACEMENT`, ...):
        ``(step, consequence)``.
    part : str or None
        The component or file it was read for (a path is shown by its name).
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
    name = os.path.basename(str(part).replace("\\", "/")) if part else "?"
    why = _why(exc, detail)
    seen = _open.get()
    if seen is None:
        log.warning("WARN: %s of %s failed: %s; %s", kind[0], name, why,
                    kind[1])
        return
    seen.setdefault(kind, []).append((name, why))


def summary(failures):
    """The lines telling ``failures`` (``{kind: [(part, why)]}``): one per
    kind, with its count, a few part names and the first reason."""
    lines = []
    for kind, items in failures.items():
        names = list(dict.fromkeys(n for n, _ in items))
        shown = ", ".join(names[:SHOWN_NAMES])
        more = f" and {len(names) - SHOWN_NAMES} more" \
            if len(names) > SHOWN_NAMES else ""
        lines.append(f"{kind[0]} failed {len(items)} time(s), on {shown}"
                     f"{more}; {kind[1]} (first: {items[0][1]})")
    return lines


def _tell(failures, tell):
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
    names = {kind: name for name, kind in KINDS.items()}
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
        # a kind of a newer sw2robot is shown by its name
        kind = KINDS.get(f.kind, (f"reading {f.kind}",
                                  "the robot may be wrong or incomplete there"))
        failures.setdefault(kind, []).append((f.part or "?", f.error))
    for line in summary(failures):
        report.note("cad", f"SolidWorks: {line}")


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
