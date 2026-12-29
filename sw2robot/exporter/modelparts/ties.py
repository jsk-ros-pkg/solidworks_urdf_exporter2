"""Choosing among candidates whose measured values tie.

Positions, distances and lengths read from an assembly agree only to the
last bits of a float when the geometry is symmetric: four identical mounts
in a square, mirrored copies, patterned screws.  Another CPU or another
extraction gives other last bits, so ``min(cands, key=distance)`` lets that
noise -- not anything the document says -- pick the candidate, and the
build of the same assembly changes.

:func:`pick_min` decides such choices in one way.  A key is a tuple compared
part by part.  For a float part every candidate within :func:`tolerance` of
the smallest value stays in; for any other part only the equal ones stay.
The parts after it (a name, the mates' order) then decide among what is
left, and the input order decides last.

Rounding each value (``round(d / tol)``) is not used: two values a hair
apart can sit on either side of a rounding border and still split.  Here
the band is measured from the smallest value itself, so values that differ
by noise are always in it together; a candidate is only out when it is a
whole tolerance farther than the best one, a real difference in the model.

:func:`clearly_below` is the same rule for a measured value against a fixed
limit:
a radius, a distance or a length compared with a round number a designer
also uses (a 3 mm cut-off meets 6 mm shafts).  Recorded as
``0.0030000000000000005`` or ``0.0029999999999999996`` such a value is the
limit itself, so it is only below the limit when it is a whole tolerance
below it; values that differ by noise always land on the same side.
"""

# metres, or whatever unit the float measures: noise in a recorded number is
# ~1e-13, a real modelling offset is far above 1e-9
TIE_ABS = 1e-9
# and the same relative to the value, for values far from 1 (squared
# distances, volumes)
TIE_REL = 1e-9


def tolerance(value):
    """How far from ``value`` another value still ties with it."""
    return TIE_ABS + TIE_REL * abs(value)


def clearly_below(value, limit):
    """Whether ``value`` is clearly less than ``limit``: by more than
    :func:`tolerance` of the limit.

    A value equal to the limit within the tolerance is not below it.  For
    "``value`` is clearly more than ``limit``" ask
    ``clearly_below(limit, value)``; "at most the limit" is
    ``not clearly_below(limit, value)``.  ``value`` or ``limit`` may be a
    numpy array: the answer is then one per entry.
    """
    return value < limit - tolerance(limit)


def _is_float(x):
    return isinstance(x, float) or type(x).__name__ in ("float64", "float32")


def _narrow(cands):
    """``cands``: list of (key tuple, item).  Keep those that tie for the
    smallest key, part by part."""
    width = max(len(k) for k, _ in cands)
    for i in range(width):
        if len(cands) == 1:
            break
        vals = [k[i] for k, _ in cands]
        best = min(vals)
        if any(_is_float(v) for v in vals):
            band = best + tolerance(best)
            cands = [c for c in cands if c[0][i] <= band]
        else:
            cands = [c for c in cands if c[0][i] == best]
    return cands


def pick_min(items, key, default=None):
    """The item with the smallest ``key``, float parts compared within
    :func:`tolerance`; ``default`` when ``items`` is empty.

    End ``key`` with something the document states (a name) so a tie does
    not fall to the input order."""
    cands = [(tuple(_as_tuple(key(x))), x) for x in items]
    if not cands:
        return default
    return _narrow(cands)[0][1]


def pick_max(items, key, default=None):
    """:func:`pick_min` for the largest key: each part of ``key`` that is a
    number is negated, so a name in it still breaks ties alphabetically
    (smallest first)."""
    def neg(x):
        k = _as_tuple(key(x))
        return tuple(-v if isinstance(v, (bool, int, float)) or _is_float(v)
                     else v for v in k)
    return pick_min(items, neg, default)


def sort_tied(items, key):
    """``items`` in the order :func:`pick_min` would take them one by one."""
    rest = list(items)
    out = []
    while rest:
        x = pick_min(rest, key)
        out.append(x)
        rest.remove(x)
    return out


def _as_tuple(k):
    return k if isinstance(k, tuple) else (k,)
