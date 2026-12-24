"""A report made in an ``except`` goes to a module's logger; a command shows
it in its terminal as the ``print`` it replaced did, a library does not
configure logging.
"""
import contextlib
import io
import logging

import pytest

from sw2robot import _log


@pytest.fixture
def clean_logger():
    log = logging.getLogger("sw2robot")
    saved = (list(log.handlers), log.level)
    log.handlers.clear()
    yield log
    log.handlers[:] = saved[0]
    log.setLevel(saved[1])


def test_importing_sw2robot_configures_no_logging(clean_logger):
    import sw2robot.editor.server.commit
    import sw2robot.editor.webserver  # noqa: F401

    assert clean_logger.handlers == []


def test_a_command_prints_the_line_as_it_was(clean_logger):
    _log.configure_cli_logging()
    _log.configure_cli_logging()
    assert len(clean_logger.handlers) == 1
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        logging.getLogger("sw2robot.editor.server.commit").warning(
            "[sw2robot.web] joints.yaml does not build as it is (x)")
        logging.getLogger("sw2robot.exporter.export").info(
            "      note: part-frame cache not written (y)")
    assert out.getvalue() == (
        "[sw2robot.web] joints.yaml does not build as it is (x)\n"
        "      note: part-frame cache not written (y)\n")
