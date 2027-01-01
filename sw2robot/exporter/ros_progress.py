"""Cancelling and progress reporting of a ROS export.

Split out of :mod:`sw2robot.exporter.ros_export`, which still exports every
name here: the build steps and the collision worker pool
(:mod:`.ros_collision`) both raise :class:`ExportCancelled` and report
progress through :func:`_report_progress`.
"""

from __future__ import annotations


class ExportCancelled(Exception):
    """Raised out of :func:`build_ros_description` when ``should_cancel`` turns
    true, so a caller (the editor's async export) can report a clean cancel
    rather than a half-built package."""


def _check_cancel(should_cancel):
    """Raise :class:`ExportCancelled` once ``should_cancel()`` is true.

    Cooperative: checked between links/meshes (CoACD itself is not
    interruptible mid-link, so a cancel lands at the next boundary)."""
    if should_cancel and should_cancel():
        raise ExportCancelled()


def _report_progress(progress, stage, done, total, detail=""):
    """Call ``progress(stage, done, total, detail)`` when there is one; stage
    in {"collision", "meshes"}.  A caller (the editor's async export) maps it
    onto its UI."""
    if progress:
        try:
            progress(stage, done, total, detail)
        except Exception:
            pass    # a broken progress display must not stop the export
