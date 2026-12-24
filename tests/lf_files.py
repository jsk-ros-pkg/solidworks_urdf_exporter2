"""Write test fixtures the way sw2robot writes its own files.

sw2robot writes text with LF on every system (``sw2robot._text_io.open_lf``).
A test that puts a joints.yaml, URDF or other file in place which sw2robot
reads back and later compares as bytes must write it the same way, or the
comparison fails on Windows, where ``Path.write_text`` writes CRLF.
"""

from sw2robot._text_io import open_lf


def write_lf(path, text):
    """Write ``text`` to ``path`` as UTF-8 with LF line ends."""
    with open_lf(path) as f:
        f.write(text)
