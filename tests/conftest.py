"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _no_background_mesh_conversion(monkeypatch):
    """Leave out the editor's background 3DXML -> GLB conversion.

    Every package open starts a thread that converts each ``.3dxml`` of the
    package, and a test's thread outlives the test: on one xdist worker they
    pile up and take the GIL from the tests after them.  No test reads that
    conversion; a mesh the viewer asks for is still converted when it is
    served.
    """
    try:
        from sw2robot.editor import webserver
    except ImportError:
        return
    monkeypatch.setattr(webserver, "_preconvert_meshes", lambda _pkg: None)


@pytest.fixture(autouse=True, scope="session")
def _reports_on_stdout_as_a_command_shows_them():
    """The ``sw2robot`` loggers' reports go to stdout as under a command
    (:func:`sw2robot._log.configure_cli_logging`), whatever test ran first:
    a test that reads what the user sees in the terminal sees them too."""
    from sw2robot._log import configure_cli_logging

    configure_cli_logging()
