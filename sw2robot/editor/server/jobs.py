"""State of the long-running jobs that the page polls."""
import copy
import re
import threading

# one extraction job at a time (SolidWorks is a singleton resource anyway)
_job = {"running": False, "log": [], "error": None, "package": None,
        "cancel": False, "cancelled": False}


_job_lock = threading.Lock()


# one switch between saved configurations at a time (it rewrites the package)
_configuration_lock = threading.Lock()


# ---- unified progress: ONE live view for the heavy jobs ---------------------
# Extract, ZIP export, CoACD/primitive preview and the joint-limit sweep all
# report into this single object, polled at /api/progress, so the UI shows one
# bar + a per-stage checklist + a log tail instead of three ad-hoc status feeds
# (issue #21).  The jobs are already one-at-a-time; _prog_start is the single
# global busy-guard (it also stops, say, an export starting mid-extract).
# The per-job dicts (_job / _coll_preview_job / _limjob) stay as the source of
# truth for job-specific mechanics (cancel flags, the CoACD parts map, the
# sweep pump); _prog is purely the client-facing reporting surface, and job
# results the client needs travel in _prog["result"].
_prog = {"job": None, "running": False, "done": True, "cancelled": False,
         "error": None,
         "gen": 0,          # bumped each job; lets stale reports be ignored
         "stages": [],      # [{"name": str, "state": "pending|active|done"}]
         "frac": None,      # 0..1 for a determinate bar, None = indeterminate
         "label": "", "sub": "",
         "log": [],         # full list; the client tails the last few
         "result": None}    # job-specific payload (package / results / parts)


_prog_lock = threading.Lock()


_PROG_LOG_CAP = 200


def _prog_start(job, stages, label=""):
    """Claim the shared progress object for ``job`` with a fresh ordered stage
    list (list of stage names).  Returns the new generation id, or None if a job
    is already running."""
    with _prog_lock:
        if _prog["running"]:
            return None
        _prog.update(
            job=job, running=True, done=False, cancelled=False, error=None,
            gen=_prog["gen"] + 1,
            stages=[{"name": s, "state": "pending"} for s in stages],
            frac=None, label=label, sub="", log=[], result=None)
        return _prog["gen"]


def _prog_gen():
    with _prog_lock:
        return _prog["gen"]


def _prog_stage(name, frac=None, label=None):
    """Advance to the named stage: every earlier stage -> done, this -> active,
    later ones stay pending.  Monotonic -- a stage before the current one never
    regresses the checklist (extract messages can arrive slightly out of order).
    ``frac`` sets the bar (None = indeterminate)."""
    with _prog_lock:
        names = [s["name"] for s in _prog["stages"]]
        if name in names:
            idx = names.index(name)
            cur = next((i for i, s in enumerate(_prog["stages"])
                        if s["state"] == "active"),
                       sum(1 for s in _prog["stages"] if s["state"] == "done"))
            if idx > cur:                     # advancing: clear the old detail
                _prog["sub"] = ""
            if idx >= cur:                    # never move the checklist backwards
                for i, s in enumerate(_prog["stages"]):
                    s["state"] = ("done" if i < idx
                                  else "active" if i == idx else "pending")
        _prog["label"] = label if label is not None else name
        _prog["frac"] = frac


def _prog_update(frac=None, label=None, sub=None, result=None):
    with _prog_lock:
        if frac is not None:
            _prog["frac"] = frac
        if label is not None:
            _prog["label"] = label
        if sub is not None:
            _prog["sub"] = sub
        if result is not None:
            _prog["result"] = result


def _prog_log(line):
    with _prog_lock:
        _prog["log"].append(str(line))
        del _prog["log"][:-_PROG_LOG_CAP]


def _prog_finish(error=None, result=None, cancelled=False):
    with _prog_lock:
        if error is None and not cancelled:
            for s in _prog["stages"]:
                s["state"] = "done"
            _prog["frac"] = 1.0
        if result is not None:
            _prog["result"] = result
        _prog.update(running=False, done=True, error=error,
                     cancelled=cancelled)


def _prog_snapshot():
    with _prog_lock:
        return copy.deepcopy(_prog)


# The extract pipeline reports free-text strings through one progress callback
# (core/export were built before the stage model).  Rather than restructure the
# exporter, classify those strings into stages HERE -- the server owns the
# stage/frac mapping, so the client just renders it (no more log-regex parsing).
_EXTRACT_STAGES = ["connect SolidWorks", "extract assembly",
                   "export meshes", "build package"]


_EXTRACT_MESH_RE = re.compile(r"exporting mesh (\d+)/(\d+)")


def _prog_extract_stage(msg):
    m = _EXTRACT_MESH_RE.search(msg)
    if m:
        i, n = int(m.group(1)), int(m.group(2))
        name = msg.split(": ", 1)[-1]
        # title = stage name (i18n), count + current mesh in the sub -- same
        # shape as the export/sweep panels
        _prog_stage("export meshes", frac=(i / n) if n else None)
        _prog_update(sub=f"{i}/{n}  {name}")
        return
    if msg.startswith("... still"):          # heartbeat: fill sub, keep stage
        _prog_update(sub=msg)
        return
    low = msg.lower()
    if "throwaway copy" in low or "solidworks" in low:
        _prog_stage("connect SolidWorks")
    elif low.startswith("reading ") or "sub-assembly" in low \
            or "limit mate" in low:
        _prog_stage("extract assembly")
    elif low.startswith("exporting "):
        _prog_stage("export meshes")
    elif "building urdf" in low or "reusing your joint config" in low:
        _prog_stage("build package")


class _CancelExtract(Exception):
    """Raised from the progress callback to abort the extract cooperatively
    when the user asked to cancel (via /api/extract/cancel)."""


        # NB: _job["running"] is cleared in each branch ABOVE, just before its
        # _prog_finish opens the shared busy-guard -- not here.  Clearing it in
        # finally would race: a new extract can claim the guard and set
        # running=True between a branch's _prog_finish and this line, and this
        # line would then wrongly clobber the new job's flag back to False.


# ---- live self-collision (autoinit.SelfCollision over the current URDF) --
# Built once per (urdf, mtime) in a background thread (~5 s: skrobot model +
# per-link convex hulls + the rest-pose baseline); a pose query is ~90 ms.
# Contacts present at the REST pose and parent/child adjacency are the
# allowed baseline -- only NEW colliding pairs are reported.
_coll_lock = threading.Lock()


_coll = {"key": None, "ctx": None, "building": False, "error": None,
         "multi_dof": {}}


# ---- CoACD collision-mesh generation (background, observable) ---------------
# CoACD decomposition is slow (tens of seconds per link), so run it as a
# background job that produces a colour-coded preview GLB per link as it goes;
# the client polls progress and pops each link's collision mesh into the viewer
# as it lands.  Parts are cached on disk, so a later collision='coacd' export is
# instant.  One job at a time.
_coll_preview_job = {"running": False, "done": 0, "total": 0, "current": None,
              "inflight": [], "parts": {}, "error": None, "quality": None,
              "mode": None, "cancel": False, "cancelled": False}


_coll_preview_lock = threading.Lock()


def _invalidate_preview_parts():
    """Discard baked link frames, including results still being computed.

    Keep the running guard until the worker exits: a second job would
    otherwise write the same GLB paths concurrently.
    """
    with _coll_preview_lock:
        _coll_preview_job["parts"] = {}
        if _coll_preview_job["running"]:
            _coll_preview_job.update(cancel=True, invalidated=True)
    with _coll_lock:
        _coll.update(key=None, ctx=None, building=False)


def _reset_coll_preview_job():
    with _coll_preview_lock:
        _coll_preview_job.update(running=False, done=0, total=0, current=None,
                          inflight=[], parts={}, error=None, quality=None,
                          mode=None, cancel=False, cancelled=False, invalidated=False)
