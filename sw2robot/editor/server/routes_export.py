"""Requests that build and download a package."""
import os
import threading
import urllib.parse

from .export import (
    _LAUNCH_IT_SH,
    _export_cancel,
    _export_fname,
    _export_gate,
    _export_lock,
    _export_out,
    _export_snapshot,
    _export_stages,
    _export_target,
    _parse_export_query,
    _run_export,
    _VariantExportError,
)
from .jobs import (
    _prog_finish,
    _prog_snapshot,
    _prog_start,
)
from .meshes import (
    _convert_3dxml_to_glb,
)
from .package_lock import (
    holding_open_package,
)


class ExportRoutes:
    """Requests that build and download a package.

    Mixed into sw2robot.editor.webserver._Handler, which has the request and the answers."""

    def _get_ros_pkg(self, path, query, cls):
        """GET /ros-pkg/<file>"""
        from ..package_uri import find_package
        rel = path[len("/ros-pkg/"):]
        package, sep, package_rel = rel.partition("/")
        root = find_package(urllib.parse.unquote(package)) if sep else None
        full = self._resolve(root, package_rel) if root else None
        if full is None or not os.path.isfile(full):
            return self.send_error(404)
        if full.lower().endswith(".3dxml") \
                and query.get("glb") == ["1"]:
            return self._send_file(_convert_3dxml_to_glb(full))
        return self._send_file(full)

    def _get_export_zip(self, path, query, cls):
        """GET /api/export/zip"""
        # SYNCHRONOUS export: kept for the launch_it.sh curl one-liner
        # (which needs a direct URL).  The editor uses the async
        # /start + /download pair below so the build shows progress.
        # NB: deliberately OUTSIDE the shared _prog busy-guard -- the
        # one-liner is fire-and-forget and expects the zip bytes back, so
        # it can't act on a 409.  It therefore runs even while an editor
        # job holds _prog (both may then warm CoACD / the disk cache at
        # once; the cache uses atomic writes, so that is safe if slower).
        cls = type(self)
        params, err = _parse_export_query(cls, query)
        if err:
            return self._send_json({"error": err[0]}, err[1])
        try:
            # the package that is open once its lock is free: another one may
            # be opened while this request waits
            with holding_open_package(lambda: cls.pkg_dir) as pkg_dir:
                robot_name, params, colors = _export_snapshot(
                    pkg_dir, cls.urdf_rel, cls.robot_name, params)
        except _VariantExportError as e:
            return self._send_json(
                {"error": str(e), "validation": e.validation}, 400)
        except ValueError as e:
            return self._send_json({"error": str(e)}, 400)
        gate = _export_gate(cls, query)
        if gate:
            return self._send_json(gate[0], gate[1])
        try:
            pkg, data = _export_target(pkg_dir, robot_name,
                                       colors, params)
        except ValueError as e:
            return self._send_json({"error": str(e)}, 400)
        fname = _export_fname(robot_name, pkg, params)
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition",
                         f'attachment; filename="{fname}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        return None

    def _get_export_zip_start(self, path, query, cls):
        """GET /api/export/zip/start"""
        # ASYNC export: build in a background thread reporting into _prog;
        # the client watches /api/progress then GETs /download.
        cls = type(self)
        params, err = _parse_export_query(cls, query)
        if err:
            return self._send_json({"error": err[0]}, err[1])
        try:
            # the package that is open once its lock is free: another one may
            # be opened while this request waits
            with holding_open_package(lambda: cls.pkg_dir) as pkg_dir:
                robot_name, params, colors = _export_snapshot(
                    pkg_dir, cls.urdf_rel, cls.robot_name, params)
        except _VariantExportError as e:
            return self._send_json(
                {"error": str(e), "validation": e.validation}, 400)
        except ValueError as e:
            return self._send_json({"error": str(e)}, 400)
        gate = _export_gate(cls, query)
        if gate:
            return self._send_json(gate[0], gate[1])
        gen = _prog_start("export", _export_stages(params))
        if gen is None:
            return self._send_json(
                {"error": "a job is already running"}, 409)
        _export_cancel.clear()
        with _export_lock:
            _export_out.update(data=None, fname=None)
        try:
            threading.Thread(
                target=_run_export,
                args=(pkg_dir, robot_name, colors, params, gen),
                daemon=True).start()
        except Exception as e:
            # the worker never ran, so it can't release the guard --
            # do it here, else _prog stays "running" and wedges every
            # later job with no way back short of a restart
            _prog_finish(error=f"{type(e).__name__}: {e}")
            return self._send_json(
                {"error": f"failed to start export: {e}"}, 500)
        return self._send_json({"started": True})

    def _get_export_zip_cancel(self, path, query, cls):
        """GET /api/export/zip/cancel"""
        # cooperative: _run_export checks _export_cancel between
        # links/meshes and finishes as cancelled at the next boundary
        snap = _prog_snapshot()
        running = snap["job"] == "export" and snap["running"]
        if running:
            _export_cancel.set()
        return self._send_json({"cancelling": running})

    def _get_export_zip_download(self, path, query, cls):
        """GET /api/export/zip/download"""
        # single-shot: take the bytes before sending them.  Freeing
        # them only after the write let a request that arrived while
        # this thread was between the write and the free download
        # the same zip a second time.
        with _export_lock:
            data, fname = _export_out["data"], _export_out["fname"]
            _export_out.update(data=None, fname=None)
        if data is None:
            return self._send_json(
                {"error": "no finished export to download"}, 404)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition",
                             f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            # the client went away mid-download: keep the zip for a
            # retry, unless a newer export has replaced it meanwhile
            with _export_lock:
                if _export_out["data"] is None:
                    _export_out.update(data=data, fname=fname)
            raise
        return None

    def _get_launch_it_sh(self, path, query, cls):
        """GET /api/launch_it.sh"""
        # one-liner build+launch (robot-compiler style):
        #   curl -s http://<host>/api/launch_it.sh | bash
        # downloads the ROS 2 package zip from /api/export/zip, builds it
        # with colcon and brings up display.launch.py
        cls = type(self)
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        from sw2robot.exporter.ros_export import ros_pkg_name
        pkg_name = (query.get("name") or [""])[0].strip() or None
        pkg = ros_pkg_name(cls.robot_name, pkg_name)
        host = self.headers.get("Host")
        if not host:            # HTTP/1.0: the address this request came in on
            host = "{}:{}".format(*self.connection.getsockname()[:2])
        # ack=1: the one-liner is fire-and-forget and can't act on the
        # default-mass gate's 409, so it always bypasses it
        zip_q = "ros=2&meshes=dae&ack=1"
        if pkg_name:
            zip_q += "&name=" + pkg_name
        zip_url = f"http://{host}/api/export/zip?{zip_q}"
        script = _LAUNCH_IT_SH.format(pkg=pkg, zip_url=zip_url)
        body = script.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/x-shellscript")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return None
