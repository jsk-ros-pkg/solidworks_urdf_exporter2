"""Where the reports of the ``sw2robot`` loggers go when a command runs.

A module reports a failure it handles with ``logging.getLogger(__name__)``
(``warning`` when it goes on, ``error`` when what was asked did not happen),
the text holding the file and the exception.  Used as a library, sw2robot
configures no logging: the program that imports it decides.  A command
entry point calls :func:`configure_cli_logging` once, so these lines appear
in its terminal as the ``print`` they replace did: the message alone, on the
standard output.
"""
import logging
import sys

_LOGGER = "sw2robot"


class _StdoutHandler(logging.StreamHandler):
    """A handler writing to the ``sys.stdout`` of the moment (a caller that
    redirects it, as a build's quiet steps do, gets the lines too)."""

    def __init__(self):
        super().__init__(sys.stdout)

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, _value):
        pass


def configure_cli_logging():
    """Print the reports of every ``sw2robot`` logger (``INFO`` and up) as
    plain lines on the standard output.  Calling it again does nothing."""
    log = logging.getLogger(_LOGGER)
    if any(isinstance(h, _StdoutHandler) for h in log.handlers):
        return
    handler = _StdoutHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
