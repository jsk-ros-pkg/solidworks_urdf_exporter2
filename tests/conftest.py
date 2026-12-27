"""Shared test setup."""
import os

# One BLAS thread per test process, set before numpy is imported: with
# ``-n auto`` every worker's SVD would otherwise start a thread per core, and
# the suite's time would depend on the machine.  A value the person set wins.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pytest  # noqa: E402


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


@pytest.fixture(autouse=True)
def _own_data_dir(tmp_path_factory, monkeypatch):
    """sw2robot's per-user data (the SolidWorks settings records) goes to a
    folder of the test, never to the user's own."""
    from sw2robot.exporter.sw_user_prefs import DATA_DIR_ENV
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path_factory.mktemp("data")))


@pytest.fixture(autouse=True)
def _fresh_group_relations(monkeypatch):
    """Start each test with no stored rigid-group relations.

    A build reuses the whole-assembly solve of an earlier build with the
    same mates and settings (``tree.read_group_relations``); a test that
    replaces a function inside the solve must see it run.
    """
    from sw2robot.exporter.modelparts import tree
    monkeypatch.setattr(tree, "_relations", type(tree._relations)())
