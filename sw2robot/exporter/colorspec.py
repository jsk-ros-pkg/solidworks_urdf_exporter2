"""The one reader of a colour value.

A colour is ``'#RRGGBB'`` / ``'#RRGGBBAA'`` (the ``#`` optional) or 3 or 4
numbers in 0..1.  ``GraphBuilder.add_part(color=)``, joints.yaml's
``colors:`` (the config check, the editor and every writer) and the mesh
writers all read a colour here, so they accept and refuse the same values.
"""

from __future__ import annotations

#: What a colour may be written as, for the messages.
COLOR_FORMS = "'#RRGGBB', '#RRGGBBAA' or 3 or 4 numbers in 0..1"


def color_rgba(color):
    """A colour as RGBA floats in 0..1.

    Parameters
    ----------
    color : str or sequence of float
        ``'#RRGGBB'`` / ``'#RRGGBBAA'`` or 3/4 numbers in 0..1.

    Returns
    -------
    list of float
        Four values; alpha 1 when not given.

    Raises
    ------
    ValueError
        Any other value, naming it and :data:`COLOR_FORMS`.
    """
    bad = ValueError(f"colour {color!r}: expected {COLOR_FORMS}")
    if isinstance(color, str):
        h = color.strip().lstrip("#")
        if len(h) not in (6, 8):
            raise bad
        try:
            vals = [int(h[i:i + 2], 16) / 255.0 for i in range(0, len(h), 2)]
        except ValueError:
            raise bad from None
    elif isinstance(color, (list, tuple)) or hasattr(color, "__array__"):
        try:
            vals = [float(c) for c in color]
        except (TypeError, ValueError):
            raise bad from None
        if len(vals) not in (3, 4) or not all(0.0 <= v <= 1.0 for v in vals):
            raise bad
    else:
        raise bad
    if len(vals) == 3:
        vals.append(1.0)
    return vals


def color_hex(color):
    """A colour as a hex string the writers and the viewer take: a string
    as written, numbers as ``'#rrggbb'`` (``'#rrggbbaa'`` with an alpha).

    Raises
    ------
    ValueError
        As :func:`color_rgba`.
    """
    vals = color_rgba(color)
    if isinstance(color, str):
        return color
    if len(color) == 3:
        vals = vals[:3]
    return "#" + "".join(f"{round(v * 255):02x}" for v in vals)
