"""Where a link's mass, centre of mass and inertia come from.

Every inertial the build writes is decided here: the source a link's own
part takes it from (an authored inertial, SolidWorks' mass properties, a
density times the SolidWorks solid's volume, a mesh estimate, a
placeholder), the rescale to a ``masses:`` target, and the rigid-body maths
that moves an inertial into another frame, scales it, or lumps several into
one.

:class:`MassModel` adds the parts of the sub-assembly instance tree, hidden
ones included: SolidWorks' mass properties of a sub-assembly count its hidden
parts, so a build that expands the sub-assembly counts them too, carried by
the parts it keeps (see ``model._carry_hidden_mass``).  Their geometry stays
out of the visuals and collisions.

An inertial is a dict ``{'mass', 'com', 'inertia'}`` (``'method'`` too once
:func:`link_inertial` has chosen its source): kg, the centre of mass in some
frame, and the six components ``(ixx, ixy, ixz, iyy, iyz, izz)`` of the
tensor about the centre of mass in that same frame, products as URDF's.
The maths is :mod:`skrobot.utils.inertia`'s.
"""

from __future__ import annotations

import numpy as np
from skrobot.utils.inertia import (
    DEFAULT_DENSITY,
    combine_inertials,
    rescale_inertial_to_mass,
    transform_inertial,
    validate_inertia,
)

from .inertia import link_inertial as mesh_inertial
from .inertia import scale_to_density, solidworks_solid_volume
from .instance_tree import POSE_TOL
from .state import package_path

# Fallback inertial when no mesh is available / its volume is unusable.
PLACEHOLDER_INERTIAL = {
    "mass": 0.1, "com": [0.0, 0.0, 0.0],
    "inertia": (1e-4, 0.0, 0.0, 1e-4, 0.0, 1e-4), "method": "placeholder",
}


def record_inertial(record, method="solidworks"):
    """A record's SolidWorks mass properties, in its own frame.

    Parameters
    ----------
    record : object
        A component or graph record with ``sw_mass``, ``sw_com`` and
        ``sw_inertia``.
    method : str
        The provenance tag of the result.

    Returns
    -------
    dict or None
        The inertial in the frame the record's mesh is exported in; None
        when the mass is missing, or the mass is positive and the centre of
        mass or the tensor is missing.  A part that weighs nothing is a
        zero inertial.
    """
    mass = _field(record, "sw_mass")
    if mass is None or not np.isfinite(float(mass)) or float(mass) < 0.0:
        return None
    if float(mass) == 0.0:
        return {"mass": 0.0, "com": [0.0, 0.0, 0.0],
                "inertia": (0.0,) * 6, "method": method}
    com, inertia = _field(record, "sw_com"), _field(record, "sw_inertia")
    if com is None or inertia is None:
        return None
    return {"mass": float(mass), "com": [float(v) for v in com],
            "inertia": tuple(float(v) for v in inertia), "method": method}


def _field(record, key):
    if isinstance(record, dict):
        return record.get(key)
    return getattr(record, key, None)


def combine(*infos):
    """Several inertials in one frame lumped into one rigid body.

    Parameters
    ----------
    *infos : dict or None
        Inertials in the same frame.  None and massless entries are skipped.

    Returns
    -------
    dict or None
        The sum, with its tensor about the combined centre of mass and the
        inputs' ``method`` tags joined with ``'+'``; None when nothing that
        weighs anything was given.
    """
    return combine_inertials(*infos)


def in_frame(info, transform):
    """An inertial expressed in another frame.

    Parameters
    ----------
    info : dict
        The inertial, in frame ``A``.
    transform : numpy.ndarray
        4x4 pose of frame ``A`` in frame ``B``.  A reflection is allowed:
        the tensor maps as ``R I R^T`` either way.

    Returns
    -------
    dict
        The same inertial in frame ``B``, with ``info``'s ``method`` (or
        ``'given'``).
    """
    T = np.asarray(transform, float)
    R = T[:3, :3]
    com = R @ np.asarray(info["com"], float) + T[:3, 3]
    tensor = R @ _tensor(info["inertia"]) @ R.T
    return {"mass": float(info["mass"]),
            "com": [float(v) for v in com],
            "inertia": _six(tensor),
            "method": info.get("method", "given")}


def _tensor(inertia):
    """The 3x3 tensor of six components ``(ixx, ixy, ixz, iyy, iyz, izz)``."""
    ixx, ixy, ixz, iyy, iyz, izz = (float(v) for v in inertia)
    return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])


def _six(tensor):
    """The six components of a 3x3 tensor."""
    return (float(tensor[0, 0]), float(tensor[0, 1]), float(tensor[0, 2]),
            float(tensor[1, 1]), float(tensor[1, 2]), float(tensor[2, 2]))


def scale_mass(mass, inertia, factor):
    """A mass and its tensor about the centre of mass scaled together.

    The centre of mass does not move: the body is the same shape, only
    denser.

    Parameters
    ----------
    mass : float
        kg.
    inertia : sequence of float or None
        The six tensor components.
    factor : float
        The scale.

    Returns
    -------
    tuple
        ``(mass, inertia)``, ``inertia`` a list (None stays None).
    """
    return (float(mass) * factor,
            None if inertia is None else [float(v) * factor for v in inertia])


def shifted_mass(info, com_shift, tensor_per_kg):
    """An inertial moved by :func:`spread_record`'s share, in its own frame.

    Parameters
    ----------
    info : dict
        The inertial.
    com_shift : sequence of float
        Metres the centre of mass moves.
    tensor_per_kg : sequence of float
        Six tensor components added per kg of ``info``'s mass.

    Returns
    -------
    dict
        The same mass, its centre of mass moved, its tensor (about the
        centre of mass) plus ``mass`` times ``tensor_per_kg``.
    """
    m = float(info["mass"])
    return dict(info,
                com=[float(a) + float(b)
                     for a, b in zip(info["com"], com_shift)],
                inertia=tuple(float(a) + m * float(b) for a, b in
                              zip(info["inertia"], tensor_per_kg)))


def spread_record(record, parts):
    """Share out between a sub-assembly's parts what its record holds
    beyond them, so they weigh what the record says together.

    SolidWorks' Override Mass Properties may state a sub-assembly's centre
    of mass and tensor apart from its parts'.  Nothing in the CAD says
    which part the difference belongs to, so the smallest moves that keep
    the record are taken, each measured against the part's own spread of
    mass: the part's second moments about its centre of mass,
    ``S = trace(I) / 2 * E - I`` (``S / m`` the covariance of its mass).
    Minimising ``sum(m d^T (S/m)^-1 d)`` over the moves ``d`` with
    ``sum(m d) = M gap`` gives ``d = (S / m) y`` with
    ``y = (sum S)^-1 M gap``: a part moves along the directions its mass
    spreads in, a flat one not through its thickness, a rod along its
    length.  Each part's tensor then takes a share of the tensor
    difference left in proportion to its own spread (``trace S``), so each
    one changes by the same fraction of its size, and the parts have the
    record's total mass, centre of mass and tensor together.

    A part whose centre of mass would leave the ellipsoid of one standard
    deviation of its own mass (``d^T (S/m)^-1 d = y^T (S/m) y > 1``) would
    weigh as no body of its shape does: then no share is given.

    Parameters
    ----------
    record : dict
        The sub-assembly's inertial.
    parts : list of dict
        Its parts' inertials, in the record's frame, with the record's
        total mass.

    Returns
    -------
    tuple
        ``(gap, shares)``: the gap (m) between the record's centre of mass
        and the parts'; ``shares`` a list of ``(com_shift, tensor_per_kg)``
        per part in the record's frame (see :func:`shifted_mass`; the
        tensor share divided by the part's mass), or None
        when the gap is within :data:`AGREE_TOL` (nothing to share) or a
        part's centre of mass would leave its own mass (no part may take
        it).  A share whose tensor is no body's is the caller's to refuse.
    """
    whole = combine(*parts)
    gap_vector = np.subtract(record["com"], whole["com"])
    gap = float(np.linalg.norm(gap_vector))
    if gap <= AGREE_TOL:
        return gap, None
    spreads = [_second_moments(p) for p in parts]
    if any(s is None for s in spreads):
        return gap, None
    total = sum(spreads)
    want = gap_vector * whole["mass"]
    try:
        y = np.linalg.solve(total, want)
    except np.linalg.LinAlgError:
        return gap, None
    if not np.allclose(total @ y, want, rtol=1e-9, atol=1e-15):
        return gap, None
    shifts = [s @ y / p["mass"] if p["mass"] > 0 else np.zeros(3)
              for p, s in zip(parts, spreads)]
    if any(p["mass"] > 0 and y @ s @ y / p["mass"] > 1.0
           for p, s in zip(parts, spreads)):
        return gap, None
    moved = combine(*(dict(p, com=np.add(p["com"], d).tolist())
                      for p, d in zip(parts, shifts)))
    left = _tensor(record["inertia"]) - _tensor(moved["inertia"])
    sizes = [float(np.trace(s)) for s in spreads]
    if not sum(sizes) > 0:
        return gap, None
    return gap, [(d, _six(left * size / sum(sizes) / p["mass"]))
                 if p["mass"] > 0 else (d, (0.0,) * 6)
                 for p, d, size in zip(parts, shifts, sizes)]


def _second_moments(info):
    """``integral of x x^T dm`` about an inertial's centre of mass, from its
    tensor; None when that is no body's (a negative spread)."""
    tensor = _tensor(info["inertia"])
    spread = np.trace(tensor) / 2.0 * np.eye(3) - tensor
    if np.linalg.eigvalsh(spread).min() < -1e-12 * max(
            float(np.abs(tensor).max()), 1e-300):
        return None
    return spread


def share_in_frame(com_shift, tensor_per_kg, rotation):
    """A :func:`spread_record` share in a part's own frame.

    Parameters
    ----------
    com_shift, tensor_per_kg
        The share in the record's frame.
    rotation : numpy.ndarray
        3x3 turn of the part's frame in the record's.

    Returns
    -------
    tuple
        ``(com_shift, tensor_per_kg)`` in the part's frame.
    """
    R = np.asarray(rotation, float)
    return (R.T @ np.asarray(com_shift, float),
            _six(R.T @ _tensor(tensor_per_kg) @ R))


# A record agrees with an arrangement of its children when its centre of
# mass is this close to theirs (m).  SolidWorks' own figures for the same
# arrangement differ by a few tenths of a millimetre when they were taken at
# another rebuild of the document; a record that is millimetres from every
# arrangement (a mirrored copy whose parts are placed another way, a typed
# centre of mass, a part the tree lacks) does not say which arrangement it
# was taken in.
AGREE_TOL = 5e-4

# The reference planes a sub-assembly's opposite-hand configuration is
# mirrored through, as reflections of the instance's own frame.
MIRROR_PLANES = tuple(np.diag(signs) for signs in (
    (-1.0, 1.0, 1.0, 1.0), (1.0, -1.0, 1.0, 1.0), (1.0, 1.0, -1.0, 1.0)))


class MassModel:
    """Mass properties of the parts of an instance tree, hidden ones included,
    as the robot poses them.

    Parameters
    ----------
    tree : InstanceTree
        The graph's sub-assembly instance tree.

    Notes
    -----
    A node weighs what its record's SolidWorks mass properties say.  A
    sub-assembly instance whose record has none weighs its parts, every
    one of them, hidden or not, as SolidWorks' mass properties of the
    sub-assembly would.

    SolidWorks takes a sub-assembly's mass properties in the sub-assembly's
    own document, with its children where that document places them.  A
    flexible instance places them elsewhere in the robot, so the record's
    centre of mass and tensor are those of a pose the robot is not in.
    Such an instance keeps the record's mass and whatever the record holds
    beyond its children (a typed value, a part the tree lacks), and moves
    its children's share from their document placements to their
    placements in the robot (see :meth:`moved`).

    The graph does not say which arrangement a record was taken in; the
    record does.  SolidWorks may have weighed the children where the
    document places them, each child's insides as its own document has
    them (the child is rigid there and flexes only higher up) or as the
    robot poses them (it is flexible there); and some records were taken
    with the children already where the robot has them.  The arrangement
    whose centre of mass the record's matches (:data:`AGREE_TOL`) is the
    one replaced by the robot's, and a record that is already the robot's
    stays as it is.  An instance then weighs the same whether a build keeps
    it whole or expands it and keeps an instance inside it whole.

    An opposite-hand (mirrored) configuration of a sub-assembly is weighed
    in its own document, but the graph's parts and document placements are
    those of the configuration it mirrors.  Its record is then that
    arrangement reflected through one of the instance's reference planes
    (:data:`MIRROR_PLANES`), and the robot places each child at its
    document placement reflected through that plane and through a plane of
    the child's own (the child is the opposite-hand copy of the part).
    Nothing has moved: the record already stands for the instance as the
    robot poses it (see :meth:`mirrored`).

    A record that matches none of them is kept as it is: what it holds
    beyond its children cannot be told from where they were (see
    :meth:`unmatched`).  A record of Override Mass Properties is the
    exception: its centre of mass is typed in the sub-assembly's document,
    so the document's arrangement is the one replaced, and what it holds
    beyond its children stays with the instance, as expanding it keeps it
    (``model._keep_overridden_mass``).
    """

    def __init__(self, tree):
        self.tree = tree
        self._posed = {}
        self._document = {}
        self._moved = {}
        self._unmatched = {}
        self._beyond = {}
        self._mirrored = {}
        self._planes = {}

    def inertial(self, node):
        """Everything ``node`` stands for, in the node's own frame, with its
        parts where the robot poses them.

        Parameters
        ----------
        node : InstanceNode
            A part or a sub-assembly instance of :attr:`tree`.

        Returns
        -------
        dict or None
            The inertial; None when the node's record has no mass and it
            is not an instance whose every part has one.
        """
        key = id(node)
        if key not in self._posed:
            self._posed[key] = self._inertial(node)
        return self._posed[key]

    def without(self, node, left_out):
        """What ``node`` weighs without the parts below it that
        ``exclude:`` takes out: the sum of its other parts where the robot
        poses them, as a build variant that merges them weighs them.

        An instance with nothing taken out weighs its :meth:`inertial`.

        Parameters
        ----------
        node : InstanceNode
            A part or a sub-assembly instance of :attr:`tree`.
        left_out : collection of str
            Instance paths below ``node``; each takes what lies inside it.

        Returns
        -------
        dict or None
            In the node's own frame; None when a part left in has no known
            mass, or nothing left weighs anything.
        """
        if not node.topmost(left_out):
            return self.inertial(node)
        parts = []
        for part in node.placements():
            if part.node.path in left_out:
                continue
            info = self.without(part.node, left_out)
            if info is None:
                return None
            parts.append(in_frame(info, part.posed))
        return combine(*parts)

    def moved(self, node):
        """Whether ``node`` weighs other than its record says because the
        robot poses its parts apart from its document.

        False for a part, for an instance with no record mass, for one
        whose parts all sit where the document the record was taken in put
        them, and for one with a part of unknown mass (nothing to move it
        by).

        An instance whose mass was overridden in SolidWorks moves its parts
        scaled to that mass, as expanding it scales them (see
        ``model._keep_overridden_mass``).

        Parameters
        ----------
        node : InstanceNode

        Returns
        -------
        bool
        """
        self.inertial(node)
        return self._moved.get(id(node), False)

    def unmatched(self, node):
        """Whether the robot places ``node``'s children apart from its
        document, yet its record matches none of their arrangements, so it
        is kept as recorded.

        Parameters
        ----------
        node : InstanceNode

        Returns
        -------
        bool
        """
        self.inertial(node)
        return self._unmatched.get(id(node), False)

    def holds_beyond(self, node):
        """Whether ``node``'s record is Override Mass Properties that says
        more than its children: its centre of mass agrees with none of the
        arrangements of them it may have been taken in (:data:`AGREE_TOL`),
        and it is no opposite-hand configuration.

        Kept whole, such an instance keeps what its record holds beyond
        its children (:meth:`inertial`); expanded, its parts share it out
        (``model._keep_overridden_mass``).  Both ask here.

        Parameters
        ----------
        node : InstanceNode

        Returns
        -------
        bool
            False too when a child's mass is unknown (nothing to compare).
        """
        self.inertial(node)
        return self._beyond.get(id(node), False)

    def mirrored(self, node):
        """Whether ``node`` is an opposite-hand configuration whose parts
        sit where its own document puts them, so it keeps its record.

        Parameters
        ----------
        node : InstanceNode

        Returns
        -------
        bool
        """
        self.inertial(node)
        return self._mirrored.get(id(node), False)

    def opposite_hand(self, node):
        """Whether ``node``'s parts are posed, and its record weighed, as
        an opposite-hand configuration of the arrangement the graph holds.

        :meth:`mirrored` without the question whether the weight would
        change: a body that weighs the same either way is told too.

        Parameters
        ----------
        node : InstanceNode

        Returns
        -------
        bool
        """
        return self._mirror_plane(node) is not None

    def own_reflection(self, node):
        """The plane of its own frame a child of an opposite-hand
        configuration is reflected through, as per-axis signs.

        The robot places such a child at ``world`` (a proper rotation),
        but the part there is the reflection of the one the graph records:
        ``world @ S`` is its document placement reflected through the
        instance's plane, ``S = inv(world) @ parent.world @ plane @ local``
        (see :meth:`opposite_hand`).  The one answer to "what does the
        child look like in its own frame" for every reader of its
        geometry: its mass, its mesh, the mates on it.

        Parameters
        ----------
        node : InstanceNode
            A child in the tree.

        Returns
        -------
        tuple of float or None
            ``(sx, sy, sz)`` with one -1 (a plane) or three (the point
            reflection, a plane and a half turn about its normal), or None
            when the parent is no opposite-hand configuration.

        Raises
        ------
        ValueError
            The parent is one, but the child is placed by no reflection of
            its own frame's axes.
        """
        parent = node.parent
        if parent is None:
            return None
        plane = self._mirror_plane(parent)
        if plane is None:
            return None
        own = np.linalg.inv(node.world) @ parent.world @ plane @ node.local
        signs = np.round(np.diag(own[:3, :3]))
        if (not np.allclose(own, np.diag([*signs, 1.0]), rtol=0.0,
                            atol=1e-6)
                or round(float(np.prod(signs))) != -1):
            raise ValueError(
                f"'{node.path}' in the opposite-hand configuration "
                f"'{parent.path}' is no reflection of its own frame's axes")
        return tuple(float(s) for s in signs)

    def document_inertial(self, node):
        """What SolidWorks weighs ``node`` at in its own document: the
        record, or, without one, the parts at their document poses.

        Parameters
        ----------
        node : InstanceNode

        Returns
        -------
        dict or None
        """
        key = id(node)
        if key not in self._document:
            own = record_inertial(node.record)
            if own is None and node.children:
                own = self._lumped((self.document_inertial(p.node),
                                    p.document) for p in node.placements())
            self._document[key] = own
        return self._document[key]

    def _inertial(self, node):
        own = record_inertial(node.record)
        if not node.children:
            return own
        placements = node.placements()
        if own is None:
            return self._lumped((self.inertial(p.node), p.posed)
                                for p in placements)
        if not own["mass"] > 0:
            return own
        own_documents, insides_posed, posed = [], [], []
        for part in placements:
            then = self.document_inertial(part.node)
            now = self.inertial(part.node)
            if then is None or now is None:
                return own
            own_documents.append(in_frame(then, part.document))
            insides_posed.append(in_frame(now, part.document))
            posed.append(in_frame(now, part.posed))
        now = combine(*posed)
        shares = [now, combine(*own_documents), combine(*insides_posed)]
        if any(share is None for share in shares):
            return own
        # the arrangement the record was taken in: nearest by centre of
        # mass, then by tensor (as for a mirror plane), so an arrangement
        # that keeps the centre of mass is told apart by its tensor
        misfits = [_misfit(share, own) for share in shares]
        best = min(range(len(shares)), key=misfits.__getitem__)
        apart = misfits[best][0] > AGREE_TOL
        overridden = bool(_field(node.record, "sw_mass_overridden"))
        if all(_same(share, now) for share in shares):
            self._beyond[id(node)] = apart and overridden
            return own
        if self._mirror_plane(node) is not None:
            self._mirrored[id(node)] = True
            return own
        if apart and overridden:
            # an Override Mass Properties centre of mass is typed in the
            # sub-assembly's own document: it stands apart from every
            # arrangement, and the document's is the one it was taken in
            self._beyond[id(node)] = True
            best = 1
        elif apart:
            self._unmatched[id(node)] = True
            return own
        then = shares[best]
        if then is now or _same(then, now):
            return own
        scale = 1.0
        if overridden:
            scale = own["mass"] / then["mass"]
        self._moved[id(node)] = True
        return _repose(own, then, now, scale)

    def _mirror_plane(self, node):
        """The reference plane (a 4x4 reflection of the node's frame) an
        opposite-hand configuration's record and children mirror its
        document arrangement through, or None.

        The record must be the document arrangement reflected: its centre
        of mass within :data:`AGREE_TOL` of the reflected arrangement's, and
        the reflected arrangement closer to it than the arrangement itself
        (by centre of mass, then tensor), so a body that looks the same
        either way is not taken for a mirror.  Every child must sit at its
        document placement reflected through the plane and through a plane
        of its own (:func:`_placed_through`); children all at their
        document placements say nothing.
        """
        key = id(node)
        if key not in self._planes:
            self._planes[key] = self._find_plane(node)
        return self._planes[key]

    def _find_plane(self, node):
        own = record_inertial(node.record)
        if not node.children or own is None or not own["mass"] > 0:
            return None
        placements = node.placements()
        if not any(part.moved() for part in placements):
            return None
        documents = []
        for part in placements:
            info = self.document_inertial(part.node)
            if info is None:
                return None
            documents.append(in_frame(info, part.document))
        document = combine(*documents)
        if document is None:
            return None
        plain = _misfit(document, own)
        for plane in MIRROR_PLANES:
            mirrored = _misfit(in_frame(document, plane), own)
            if (mirrored[0] <= AGREE_TOL and mirrored < plain
                    and _placed_through(placements, plane)):
                return plane
        return None

    @staticmethod
    def _lumped(placed):
        """The sum of ``(inertial, pose)`` pairs; None when one inertial
        is."""
        parts = []
        for info, pose in placed:
            if info is None:
                return None
            parts.append(in_frame(info, pose))
        return combine(*parts) or {
            "mass": 0.0, "com": [0.0, 0.0, 0.0], "inertia": (0.0,) * 6,
            "method": "solidworks"}


def _placed_through(placements, mirror):
    """Whether every child sits at its document placement mapped by
    ``mirror`` and then reflected through a plane of its own frame.

    ``local^-1 mirror^-1 posed`` must be a reflection through a plane
    through the child's origin (determinant -1, its own inverse, no
    translation): the child is the opposite-hand copy of its part, and no
    motion is left over.  A reflection through an offset plane would hide a
    slide along its normal.

    Parameters
    ----------
    placements : list of PlacedPart
        The instance's children.
    mirror : numpy.ndarray
        4x4 reflection of the instance's frame (a reference plane).

    Returns
    -------
    bool
    """
    back = np.linalg.inv(mirror)
    for part in placements:
        rest = np.linalg.inv(part.document) @ back @ part.posed
        if (abs(np.linalg.det(rest[:3, :3]) + 1.0) > POSE_TOL
                or np.linalg.norm(rest[:3, 3]) > POSE_TOL
                or not np.allclose(rest @ rest, np.eye(4), rtol=0.0,
                                   atol=POSE_TOL)):
            return False
    return True


def _misfit(info, record):
    """How far an arrangement is from a record: the centre-of-mass gap
    (m), then the largest tensor difference relative to the record's
    largest component.  The gap is rounded to :data:`POSE_TOL`, so gaps
    equal up to the rounding of composed poses tie and the tensor decides;
    compared as a tuple, it ranks the arrangements a record may have been
    taken in."""
    gap = float(np.linalg.norm(np.subtract(info["com"], record["com"])))
    gap = round(gap / POSE_TOL) * POSE_TOL
    tensor = _tensor(record["inertia"])
    scale = float(np.abs(tensor).max()) or 1.0
    return gap, float(np.abs(_tensor(info["inertia"]) - tensor).max()) / scale


def _same(a, b):
    """Whether two inertials in one frame are the same body, up to the
    rounding of composed poses (:data:`POSE_TOL`)."""
    return (abs(a["mass"] - b["mass"]) <= 1e-12 * max(a["mass"], 1.0)
            and np.allclose(a["com"], b["com"], rtol=0.0, atol=POSE_TOL)
            and np.allclose(_tensor(a["inertia"]), _tensor(b["inertia"]),
                            rtol=1e-6, atol=1e-15))


def _moments(info):
    """Mass, first moment and tensor about the frame origin of an inertial
    (zeros for None)."""
    if info is None:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    m = float(info["mass"])
    c = np.asarray(info["com"], float)
    origin = _tensor(info["inertia"]) + m * (c @ c * np.eye(3)
                                             - np.outer(c, c))
    return m, m * c, origin


def _repose(own, then, now, scale=1.0):
    """``own`` with the share ``then`` replaced by ``now``: the same parts,
    first where a document put them and then where the robot poses them.

    All three are in one frame.  The mass is ``own``'s; ``then`` and
    ``now`` count ``scale`` times (an overridden mass spread over the
    parts).  When the record and the parts disagree so far that the result
    is not a physical body, only the centre of mass moves and the record's
    tensor about it is kept (its ``method`` then ends in ``+posed-com``).
    """
    m, first, origin = _moments(own)
    _, first_then, origin_then = _moments(then)
    _, first_now, origin_now = _moments(now)
    first = first + scale * (first_now - first_then)
    com = first / m
    about_com = (origin + scale * (origin_now - origin_then)
                 - m * (com @ com * np.eye(3) - np.outer(com, com)))
    inertia = _six((about_com + about_com.T) / 2.0)
    method = own.get("method", "solidworks")
    if validate_inertia(m, inertia):
        inertia = tuple(own["inertia"])
        method += "+posed-com"
    return {"mass": m, "com": [float(v) for v in com], "inertia": inertia,
            "method": method}


def link_inertial(comp, mesh_dir, density):
    """The inertial a component's link gets, in the link frame.

    Source priority:

    0. A complete authored inertial (``comp.inertial_override``), already in
       the link frame -- currently the SW2URDF payload's own mass properties
       under ``sw2urdf_config: sw2urdf_compat``.  It states the answer
       outright, so nothing is recomputed and the build's global density
       does not apply -- but a per-link ``densities:`` entry does: what the
       user states for the link wins over the add-in's numbers (step 2).
    1. SolidWorks-native mass properties (exact CAD geometry + material /
       manual override), unless the caller passed an explicit global
       ``density`` or the link carries a per-link density override -- both of
       which mean "drive the mass from this density instead".
    2. With such a density: the density times the volume of the SolidWorks
       solid (its mass over its material density), with that solid's com and
       its inertia scaled to the new mass (``solidworks_volume``).  Exact, and
       no mesh is involved.  Without a SolidWorks solid but with an
       authored inertial and the CAD material density it was computed with,
       the authored values are scaled the same way (``sw2urdf_volume``).
    3. Only when SolidWorks gave no usable volume: the mesh estimate (volume x
       density via trimesh), with the part's SolidWorks material density
       winning over the global default.
    4. A small placeholder if none of these is usable.

    The weight the link carries for parts the build keeps no geometry of
    (``comp.carried_mass``, the hidden parts of an expanded sub-assembly) is
    added to that, its tag ``+hidden``.

    Then, if the link carries a per-link target mass (``comp.mass_target``,
    the ``masses:`` override), whatever inertial the above produced is
    rescaled to that exact weight (mass + tensor scale together, com
    unchanged).

    Last, the fields of the link's ``inertial:`` entry
    (``comp.inertial_entry``) replace the ones computed, as written: they
    are in the link frame as the URDF writes it, the tensor about the
    centre of mass.

    Parameters
    ----------
    comp : Component
        The link's component; its mesh is placed in the link frame by
        ``visual_xyz`` / ``visual_rpy``.
    mesh_dir : str or None
        The package directory the mesh paths are relative to.
    density : float or None
        The build's global density override (kg/m^3).

    Returns
    -------
    dict
        ``{'mass', 'com', 'inertia', 'method'}`` in the link frame.
    """
    info = None
    authored = _authored_inertial(comp)
    # the user's per-link `densities:` entry wins over every number computed
    # for the link (SolidWorks' or the add-in's); the build's global density
    # only over SolidWorks' own
    link_density = bool(getattr(comp, "density_override", False))
    if authored is not None and not link_density:
        info = authored                                     # 0.
    elif density is None and not link_density:             # 1.
        # SI already (kg, metres, kg.m^2) and expressed in the part's OWN
        # frame -- the frame the mesh is exported in -- so the visual origin
        # maps them into the link frame exactly as the mesh path does, with
        # NO extra scaling.
        info = transform_inertial(
            getattr(comp, "sw_mass", None), getattr(comp, "sw_com", None),
            getattr(comp, "sw_inertia", None),
            comp.visual_xyz, comp.visual_rpy, method="solidworks")
    # per-link density: the part's SolidWorks material (or its `densities:`
    # override) wins over the global default
    d = (getattr(comp, "density", None)
         or (density if density is not None else DEFAULT_DENSITY))
    # 2. density x the SolidWorks solid's volume, with that solid's com and
    # inertia.  The volume was taken before an override replaced the density.
    if info is None:
        volume = getattr(comp, "sw_volume", None)
        if volume is None and not link_density:
            volume = solidworks_solid_volume(comp)
        solid = transform_inertial(
            getattr(comp, "sw_mass", None), getattr(comp, "sw_com", None),
            getattr(comp, "sw_inertia", None),
            comp.visual_xyz, comp.visual_rpy, method="solidworks")
        if volume is not None and solid is not None:
            info = scale_to_density(solid, volume, d, "solidworks_volume")
    # 2b. no SolidWorks solid, but the add-in's inertial and the material it
    # was computed with: the same scaling, on the add-in's values
    if info is None and authored is not None:
        cad = getattr(comp, "cad_density", None)
        if cad:
            info = scale_to_density(authored, authored["mass"] / float(cad),
                                    d, "sw2urdf_volume")
    # 3. Mesh estimate
    if info is None and comp.mesh_file and mesh_dir:
        info = mesh_inertial(
            package_path(mesh_dir, comp.mesh_file),
            comp.visual_xyz, comp.visual_rpy, density=d)
    if info is None:
        info = PLACEHOLDER_INERTIAL
    # the weight of the parts this link carries without their geometry (the
    # hidden parts of an expanded sub-assembly), in the part's own frame
    carried = getattr(comp, "carried_mass", None)
    if carried:
        info = combine(info, transform_inertial(
            carried["mass"], carried["com"], carried["inertia"],
            comp.visual_xyz, comp.visual_rpy, method="hidden"))
    return with_link_mass_settings(
        info, getattr(comp, "mass_target", None),
        getattr(comp, "inertial_entry", None), comp.link_name)


def _authored_inertial(comp):
    """The complete inertial authored for ``comp`` (``inertial_override``,
    link frame), as an inertial dict, or None."""
    override = getattr(comp, "inertial_override", None)
    if not override:
        return None
    return {"mass": float(override["mass"]),
            "com": [float(v) for v in override["com"]],
            "inertia": tuple(float(v) for v in override["inertia"]),
            "method": "sw2urdf"}


def with_link_mass_settings(info, mass_target, entry, link):
    """A link's computed inertial with its ``masses:`` and ``inertial:``
    entries applied, as :func:`link_inertial` applies them last.

    The URDF writer applies them the same way to a link of several parts,
    on the inertial of all its parts folded together.

    Parameters
    ----------
    info : dict
        ``{'mass', 'com', 'inertia', 'method'}`` computed, link frame.
    mass_target : float or None
        The ``masses:`` target (kg): the inertial is rescaled to it, mass
        and the full tensor together, the com unchanged
        (skrobot.utils.inertia.rescale_inertial_to_mass).
    entry : dict or None
        The ``inertial:`` entry (:func:`parse_inertial_entry`): its fields
        replace the ones computed, as written (link frame of the URDF,
        about the com).
    link : str
        The link, for the error of :func:`with_inertial_entry`.

    Returns
    -------
    dict
    """
    if mass_target:
        info = rescale_inertial_to_mass(info, mass_target)
    info = _without_noise(info)
    if entry:
        info = with_inertial_entry(info, entry, link)
    return info


#: the fields of an ``inertial:`` entry, in the order the tensor tuple keeps
INERTIA_FIELDS = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
INERTIAL_FIELDS = ("mass", "com", *INERTIA_FIELDS)


def parse_inertial_entry(link, value):
    """The joint config's ``inertial:`` entry of ``link``, checked.

    Parameters
    ----------
    link : str
        The key the entry is written under, for the error.
    value : dict
        Any of ``mass`` (kg), ``com`` ([x, y, z], metres) and ``ixx`` ...
        ``iyz`` (kg m^2 about the centre of mass, URDF's sign convention:
        the products are the tensor's off-diagonal entries).

    Returns
    -------
    dict
        The fields given, as floats (``com`` a list of three).

    Raises
    ------
    ConfigError
        On an unknown field, a value that is not a number, a ``com`` that is
        not three numbers or a mass that is not positive.
    """
    from .jointcfg import ConfigError

    where = f"inertial: '{link}'"
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: expected a mapping of "
                          f"{', '.join(INERTIAL_FIELDS)}, got {value!r}")
    unknown = [k for k in value if k not in INERTIAL_FIELDS]
    if unknown:
        raise ConfigError(f"{where}: unknown field(s) {', '.join(map(str, unknown))}; "
                          f"use {', '.join(INERTIAL_FIELDS)}")
    out = {}
    for key, v in value.items():
        try:
            if key == "com":
                if not isinstance(v, (list, tuple)) or len(v) != 3:
                    raise TypeError
                num = [float(x) for x in v]
                ok = all(np.isfinite(num))
            else:
                if isinstance(v, bool):
                    raise TypeError
                num = float(v)
                ok = bool(np.isfinite(num))
        except (TypeError, ValueError):
            want = "three numbers [x, y, z]" if key == "com" else "a number"
            raise ConfigError(f"{where}: {key} {v!r} is not {want}") from None
        if not ok:
            raise ConfigError(f"{where}: {key} {v!r} is not finite")
        out[key] = num
    if "mass" in out and not out["mass"] > 0:
        raise ConfigError(f"{where}: mass {out['mass']:g} is not positive")
    return out


def with_inertial_entry(info, entry, link):
    """``info`` with the fields of an ``inertial:`` entry put in place.

    The fields the entry omits keep their values in ``info``.  The result
    must be physically valid: a positive mass and a tensor that is positive
    definite and obeys the triangle inequality.

    Raises
    ------
    ConfigError
        Naming ``link``, when the result is not physically valid.
    """
    from .jointcfg import ConfigError

    inertia = list(info["inertia"])
    for i, key in enumerate(INERTIA_FIELDS):
        if key in entry:
            inertia[i] = float(entry[key])
    out = {"mass": float(entry.get("mass", info["mass"])),
           "com": [float(v) for v in entry.get("com", info["com"])],
           "inertia": tuple(inertia), "method": "inertial"}
    problems = validate_inertia(out["mass"], out["inertia"])
    if problems:
        raise ConfigError(
            f"inertial: link '{link}' is not physically valid: "
            f"{'; '.join(problems)} -- fix its `inertial:` entry in the "
            f"joint config")
    return out


# Below these fractions of the link's own scale an inertial's numbers are the
# rounding left by its frame transforms: a tensor entry against the largest
# principal moment, a com coordinate against the link's size (the larger of
# the com's distance from the link origin and the radius of gyration about
# the largest principal axis).  Relative, so a small part's real values,
# 1e-12 kg m^2 and less, are kept.
_COM_NOISE = 1e-12
_INERTIA_NOISE = 1e-12


def _without_noise(info):
    """``info`` with its rounding-noise com coordinates and tensor entries 0.

    A product of inertia that is zero comes out of the frame transforms as
    something like ``+-1e-23``, its sign set by the order the CPU's kernels
    add in; printed, the same link differed between machines.  An entry is
    noise only against the link's own scale (see :data:`_INERTIA_NOISE`).
    An authored inertial (``sw2urdf``) is copied, not computed, and is left
    as it is.

    Parameters
    ----------
    info : dict
        ``{'mass', 'com', 'inertia', 'method'}``.

    Returns
    -------
    dict
        A new dict with the noise set to 0.
    """
    if info.get("method") == "sw2urdf":
        return info
    tensor = [float(v) for v in info["inertia"]]
    ixx, ixy, ixz, iyy, iyz, izz = tensor
    moment = float(np.max(np.abs(np.linalg.eigvalsh(np.array(
        [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])))))
    com = [float(v) for v in info["com"]]
    mass = float(info.get("mass") or 0.0)
    gyration = float(np.sqrt(moment / mass)) if mass > 0.0 else 0.0
    size = max(float(np.linalg.norm(com)), gyration)
    return dict(
        info,
        com=[0.0 if abs(v) <= _COM_NOISE * size else v for v in com],
        inertia=tuple(0.0 if abs(v) <= _INERTIA_NOISE * moment else v
                      for v in tensor))
