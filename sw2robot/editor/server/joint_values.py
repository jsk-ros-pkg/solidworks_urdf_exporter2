"""Whether a built joint has the values an edit asked for."""
import math

# Optional joint physics: (urdf element, ((urdf attr, payload key), ...)) in
# write order.  Shared by the served-URDF patcher and the joints.yaml patcher so
# both agree on element names, attribute order and the cal_rising/cal_falling ->
# rising/falling mapping.  effort/velocity are handled separately (they live in
# <limit>).  An edit carries only the fields the user changed: a null field
# clears that attribute, a field not sent keeps what the joint has.
_PHYS_ELEMS = (
    ("dynamics", (("damping", "damping"), ("friction", "friction"))),
    ("safety_controller", (("soft_lower_limit", "soft_lower_limit"),
                           ("soft_upper_limit", "soft_upper_limit"),
                           ("k_position", "k_position"),
                           ("k_velocity", "k_velocity"))),
    ("calibration", (("rising", "cal_rising"), ("falling", "cal_falling"))),
)


_PHYS_KEYS = tuple(k for _tag, pairs in _PHYS_ELEMS for _attr, k in pairs)


def _urdf_num_eq(text, value):
    """Whether a URDF number attribute ``text`` is ``value`` as the writer
    rounds it (six significant digits, :func:`~sw2robot.exporter.geometry.
    fmt_urdf_num`)."""
    if text is None or value is None:
        return False
    try:
        got = float(text)
    except ValueError:
        return False
    return math.isclose(got, float(value), rel_tol=1e-5, abs_tol=1e-9)


def _limit_in_joint(joint, lower, upper, continuous):
    """Whether ``joint`` has the range an edit asked for."""
    if joint is None:
        return False
    if continuous:
        return joint.get("type") == "continuous"
    lim = joint.find("limit")
    return (lim is not None
            and _urdf_num_eq(lim.get("lower"), _saved_limit(lower))
            and _urdf_num_eq(lim.get("upper"), _saved_limit(upper)))


def _range_type(jtype, sweep):
    """The type a joint of type ``jtype`` is saved as when it gets a range.

    A range found by the auto-limits sweep (``sweep``) turns a continuous
    joint revolute, as the sweep turns a revolute joint that hits nothing
    continuous; a range typed by hand keeps the type (and is refused on a
    joint that has no range).  CAD mode and URDF mode both ask this.
    """
    return "revolute" if sweep and jtype == "continuous" else jtype


def _requested_limit(lm, joint):
    """The ``(lower, upper)`` a range edit ``lm`` asks for.

    A bound the edit does not send is the one ``joint`` (the served URDF's
    ``<joint>`` element) has, so a request that changes one end never writes
    the other from what the page believed.

    Raises
    ------
    ValueError
        When a bound is neither sent nor in the joint's ``<limit>``.
    """
    lim = None if joint is None else joint.find("limit")
    out = []
    for key in ("lower", "upper"):
        if lm.get(key) is not None:
            out.append(float(lm[key]))
        elif lim is not None and lim.get(key) is not None:
            out.append(float(lim.get(key)))
        else:
            raise ValueError(f"'{lm.get('child')}' has no {key} bound to "
                             f"keep: send both ends of the range")
    return tuple(out)


def _saved_limit(value):
    """``value`` as joints.yaml keeps a range bound
    (:data:`~sw2robot.exporter.jointsdoc.LIMIT_FORMAT`), which is all a rebuilt
    URDF can have of it: comparing the unrounded value would call a small
    bound (|value| < 0.5 or so) not applied."""
    from sw2robot.exporter.jointsdoc import LIMIT_FORMAT, format_number
    if value is None:
        return None
    return float(format_number(value, LIMIT_FORMAT).text)


def _physics_in_joint(joint, phys):
    """Whether ``joint`` has the physics ``phys`` asks for: every field set
    is there with its value, every optional element field cleared (None) is
    absent; a field not sent is not compared.  A cleared effort / velocity is the writer's default and is not
    compared."""
    if joint is None:
        return False
    lim = joint.find("limit")
    for key in ("effort", "velocity"):
        v = phys.get(key)
        if v is not None and (lim is None
                              or not _urdf_num_eq(lim.get(key), v)):
            return False
    for tag, pairs in _PHYS_ELEMS:
        el = joint.find(tag)
        for attr, key in pairs:
            if key not in phys:
                continue
            v = phys[key]
            got = None if el is None else el.get(attr)
            if v is None:
                if got is not None:
                    return False
            elif not _urdf_num_eq(got, v):
                return False
    return True


def _mimic_in_joint(joint, master, multiplier, offset, clear):
    """Whether ``joint`` follows ``master`` as an edit asked (or, with
    ``clear``, follows nothing)."""
    if joint is None:
        return False
    m = joint.find("mimic")
    if clear:
        return m is None
    return (m is not None and m.get("joint") == master
            and _urdf_num_eq(m.get("multiplier", "1"), multiplier)
            and _urdf_num_eq(m.get("offset", "0"), offset))


def _axis_reversed(old, new):
    """Whether axis ``new`` is the non-zero axis ``old`` negated."""
    return (old is not None and new is not None and len(old) == len(new)
            and any(old)
            and all(math.isclose(a, -b, abs_tol=1e-6)
                    for a, b in zip(old, new)))


def _axis_of(joint):
    """The ``<axis xyz>`` of ``joint`` as a tuple of floats, or None."""
    ax = None if joint is None else joint.find("axis")
    if ax is None:
        return None
    try:
        return tuple(float(v) for v in ax.get("xyz", "").split())
    except ValueError:
        return None
