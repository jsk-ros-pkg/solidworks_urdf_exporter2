"""The build report: what a build inferred or corrected on its own.

A build that guesses a value the package does not state (a part with no mate
fixed to the base, an axis-less movable joint made fixed, a limit mate
overridden by a width mate) still succeeds, but the guess is not hidden in one
line of the console log: every such decision is a :class:`Note`, and the build
writes the notes beside that URDF as ``<urdf stem>.build_report.json``
(:func:`report_path`).  The editor shows them after each rebuild.

What the user asked for and the build cannot honour is not a note: that stops
the build (``ConfigError``, ``VariantError``, ``OutputInvalid``).

Use :func:`note` where the build used to print a ``WARN`` line; it prints the
same line, and records it when a :func:`collecting` block is open.  A step
whose console lines are kept to be shown again (a reused answer) prints them
with :func:`say`, which also keeps them when a :func:`keeping_lines` block is
open.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import os
from collections.abc import Iterator
from dataclasses import asdict, dataclass

from sw2robot._cached_file import replace_text

#: The kinds of note, and what each means.
KINDS = {
    "inferred": "a value the package does not state, guessed by the build",
    "corrected": "a stated value the build replaced with another",
    "cad": "information from the CAD extraction that does not fit the model",
    "physics": "a value written as is that a simulator may not accept",
    "migration": "a setting written in an older form that still works",
}


@dataclass(frozen=True)
class Note:
    """One decision the build took on its own.

    Parameters
    ----------
    kind : str
        One of :data:`KINDS`.
    message : str
        What was decided, in one line.
    subject : str or None
        The link, joint or setting it is about, when there is one.
    """

    kind: str
    message: str
    subject: str | None = None


_notes: contextvars.ContextVar[list[Note] | None] = contextvars.ContextVar(
    "sw2robot_build_notes", default=None)
_lines: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "sw2robot_console_lines", default=None)


def say(line: str) -> None:
    """Print ``line`` and keep it in the open :func:`keeping_lines` block.

    The line goes to the ``sys.stdout`` of the moment as it is made; nothing
    here replaces ``sys.stdout``, which other threads share.
    """
    print(line)
    lines = _lines.get()
    if lines is not None:
        lines.append(line)


@contextlib.contextmanager
def keeping_lines() -> Iterator[list[str]]:
    """Keep the lines :func:`say` prints in the block, in the list it yields.

    The list is the block's own and the context's own: a line another thread
    prints meanwhile, or one printed without :func:`say`, is not in it.
    """
    lines: list[str] = []
    token = _lines.set(lines)
    try:
        yield lines
    finally:
        _lines.reset(token)


def note(kind: str, message: str, subject: str | None = None,
         indent: str = "      ", echo: bool = True,
         once: bool = False) -> None:
    """Print ``WARN: message`` and record it in the open report.

    Parameters
    ----------
    kind : str
        One of :data:`KINDS`.
    message : str
        The line, without the ``WARN:`` prefix.
    subject : str, optional
        The link, joint or setting it is about.
    indent : str
        The console line's indent.
    echo : bool
        False when the caller has already told the console (a Python
        warning, a longer block of lines).
    once : bool
        True for a note many callers make about the same thing: it is left
        out when the open report already holds the same note.

    Raises
    ------
    ValueError
        When ``kind`` is not one of :data:`KINDS`.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown build note kind {kind!r}; "
                         f"one of {sorted(KINDS)}")
    notes = _notes.get()
    made = Note(kind, message, subject)
    if once and notes is not None and made in notes:
        return
    if echo:
        say(f"{indent}WARN: {message}")
    if notes is not None:
        notes.append(made)


@contextlib.contextmanager
def collecting() -> Iterator[list[Note]]:
    """Record the notes of the block in the list it yields.

    The list is the block's own: a build run inside another block (the
    editor rebuilding while it answers a request) reports only its notes.
    """
    notes: list[Note] = []
    token = _notes.set(notes)
    try:
        yield notes
    finally:
        _notes.reset(token)


def record(notes: list[Note], indent: str = "      ",
           echo: bool = True) -> None:
    """Print and record again ``notes`` a :func:`collecting` block took.

    For a step whose answer is reused from an earlier run with the same
    inputs: its build reports the same notes as the run that worked it out.
    ``echo`` is False when the notes were printed as they were taken.
    """
    for n in notes:
        note(n.kind, n.message, n.subject, indent=indent, echo=echo)


@contextlib.contextmanager
def ignoring() -> Iterator[None]:
    """Record nothing from the block.

    For a model built only to compare against (a variant's normal model):
    its notes belong to the build that makes that model its output.
    """
    token = _notes.set(None)
    try:
        yield
    finally:
        _notes.reset(token)


def report_path(pkg_dir: str, urdf_path: str) -> str:
    """Where the build of ``urdf_path`` writes its report.

    Parameters
    ----------
    pkg_dir : str
        The package.
    urdf_path : str
        The URDF the build wrote (absolute or relative to ``pkg_dir``).

    Returns
    -------
    str
        ``<urdf stem>.build_report.json`` in the URDF's folder (a variant
        build leaves the files beside the package as they are).
    """
    path = urdf_path if os.path.isabs(urdf_path) else os.path.join(
        pkg_dir, urdf_path)
    return os.path.splitext(path)[0] + ".build_report.json"


def write_report(pkg_dir: str, urdf_path: str, notes: list[Note]) -> str:
    """Write the report of the build of ``urdf_path``; return its path.

    Notes repeated word for word (the same decision reached by two passes of
    the build) are written once, in the order first seen.
    """
    seen = set()
    unique = []
    for n in notes:
        if n not in seen:
            seen.add(n)
            unique.append(n)
    path = report_path(pkg_dir, urdf_path)
    rel = os.path.relpath(os.path.abspath(urdf_path), os.path.abspath(pkg_dir))
    replace_text(path, json.dumps({"urdf": rel.replace(os.sep, "/"),
                                   "notes": [asdict(n) for n in unique]},
                                  indent=1, ensure_ascii=False) + "\n")
    return path


def read_report(pkg_dir: str, urdf_path: str) -> list[dict[str, str | None]]:
    """The notes of the last build of ``urdf_path``; empty when there is no
    report (a package built before reports existed, or a URDF-mode one)."""
    path = report_path(pkg_dir, urdf_path)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return []
    return list(data.get("notes") or [])
