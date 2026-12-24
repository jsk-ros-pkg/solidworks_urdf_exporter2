"""Parts the build makes into one rigid body.

Several parts of the CAD can end up as one URDF link, each in its own
route:

- **kept whole** (:data:`KEPT_WHOLE`): a sub-assembly instance the build does
  not expand is one :class:`~.model.Component`.  Its link frame is the
  instance's own frame and its inertial is the instance record's SolidWorks
  mass properties, or, when the record has none, the sum of its parts
  (:func:`whole_instance_inertial`).
- **build variant** (:data:`VARIANT`): a variant link is one member (its
  carrier) placed in the variant link's frame; the other members hang from
  it on fixed joints and are folded into it when the URDF is written.
- **SW2URDF link** (:data:`SW2URDF`): a link of an embedded SW2URDF
  configuration names a main component and may list ``extra_components``;
  the extras hang from the main component on fixed rows and are folded into
  it when the URDF is written.

A folded group's inertial is the members' own inertials, each in the link
frame, combined about their joint centre of mass
(:func:`~.mass_model.combine`).  The URDF writer computes it at write time
with skrobot's ``merge_fixed_links``, which uses the same combination on the
inertials it has written; :func:`group_inertial` computes it from the
members' inertials directly.

Two other routes hold parts rigidly together but keep each part a link of
its own, so they are not folded:

- an SW2URDF link whose sub-assembly the build expanded
  (:func:`expanded_sw2urdf_group`): its parts hang from the part that
  carries the link's joints on fixed rows, as :data:`SW2URDF` groups with
  ``folded=False``;
- the mate-less islands of an expanded sub-assembly
  (``model._lock_mate_less_children``): a LOCK edge to the part fixed to
  the sub-assembly's frame, which that part is not a member of, so the
  island is no group here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mass_model import combine, in_frame

# the route that made a group (RigidGroup.kind)
KEPT_WHOLE = "kept_whole"
VARIANT = "variant"
SW2URDF = "sw2urdf"
KINDS = (KEPT_WHOLE, VARIANT, SW2URDF)


@dataclass(frozen=True)
class RigidGroup:
    """Parts that move as one rigid body.

    Attributes
    ----------
    link : str
        The name of the link the group becomes: the instance's component
        name, the variant link's name, or the SW2URDF link's main
        component.
    carrier : str
        The member whose component the link is built on.  For a kept-whole
        instance this is the instance itself.
    members : tuple of str
        Every member, the carrier included, in the route's order.  Names
        are the route's own: component names in a build, link names in a
        variant, full part paths for a kept-whole instance.
    kind : str
        The route, one of :data:`KINDS`.
    folded : bool
        True when the members become one link (the riders are folded into
        the carrier when the URDF is written); False when each member stays
        a link of its own, held to the carrier by a fixed joint.
    """

    link: str
    carrier: str
    members: tuple
    kind: str
    folded: bool = True

    @property
    def riders(self):
        """tuple of str : The members other than the carrier, in order."""
        return tuple(m for m in self.members if m != self.carrier)


def whole_instance_inertial(node, mass, world):
    """The inertial of a kept-whole instance, in its link frame.

    Parameters
    ----------
    node : InstanceNode
        The instance in the graph's instance tree.
    mass : MassModel
        Mass properties of that tree.
    world : numpy.ndarray
        4x4 pose of the instance's link frame in the root frame.

    Returns
    -------
    dict or None
        The record's mass properties when it has them, else the sum of its
        parts (see :meth:`~.mass_model.MassModel.inertial`), in the link
        frame; None when neither is known.
    """
    info = mass.inertial(node)
    if info is None:
        return None
    return in_frame(info, np.linalg.inv(world) @ node.world)


def group_inertial(group, inertial_of, world_of):
    """The inertial of a folded group, in the carrier's link frame.

    Parameters
    ----------
    group : RigidGroup
        The group.
    inertial_of : callable
        ``name -> dict or None``: a member's inertial in its own link
        frame.  None (a frame-only member) adds nothing.
    world_of : callable
        ``name -> numpy.ndarray``: a member's link frame in the root frame.

    Returns
    -------
    dict or None
        The members' inertials combined (:func:`~.mass_model.combine`);
        None when no member weighs anything.
    """
    to_carrier = np.linalg.inv(world_of(group.carrier))
    infos = []
    for m in group.members:
        info = inertial_of(m)
        if info is not None:
            infos.append(in_frame(info, to_carrier @ world_of(m)))
    return combine(*infos)


def variant_group(link, members, carrier):
    """A build variant's link as a group.

    Parameters
    ----------
    link : str
        The variant link's name.
    members : sequence of str
        The links of the expanded model it is made of.
    carrier : str
        The member whose component becomes the variant link.

    Returns
    -------
    RigidGroup
    """
    return RigidGroup(link=link, carrier=carrier, members=tuple(members),
                      kind=VARIANT)


def sw2urdf_groups(swcfg):
    """The links of a SW2URDF mapping as groups.

    Parameters
    ----------
    swcfg : dict
        The SW2URDF mapping; ``swcfg["links"]`` maps a main component to its
        link record, which may list ``extra_components``.

    Returns
    -------
    list of RigidGroup
        One per link, in the mapping's order, carried by the main
        component, its extra components the riders.
    """
    return [RigidGroup(link=main, carrier=main,
                       members=(main, *(rec.get("extra_components") or [])),
                       kind=SW2URDF)
            for main, rec in swcfg["links"].items()]


def expanded_sw2urdf_group(link, anchor, names, exclude=()):
    """A SW2URDF link whose sub-assembly the build expanded, as a group.

    Parameters
    ----------
    link : str
        The SW2URDF link's main component, a sub-assembly instance.
    anchor : str
        The part its joint rows were bound to.
    names : sequence of str
        The build's component names, in order.
    exclude : container of str
        Parts that are not held to ``anchor`` (they are the child of a
        joint of their own).

    Returns
    -------
    RigidGroup
        Not folded: the parts of the instance stay links of their own.
    """
    riders = [n for n in names if n.startswith(link + "/")
              and n != anchor and n not in exclude]
    return RigidGroup(link=link, carrier=anchor, members=(anchor, *riders),
                      kind=SW2URDF, folded=False)


def lumped_links(groups, link_of):
    """The link names the URDF writer folds into their carriers.

    Parameters
    ----------
    groups : iterable of RigidGroup
        The model's groups.
    link_of : Mapping
        Member name -> its link name; a member it does not hold is not in
        the model and is skipped.

    Returns
    -------
    list of str
        The riders of every folded group, in order.
    """
    out = []
    for g in groups:
        if not g.folded:
            continue
        for m in g.riders:
            ln = link_of.get(m)
            if ln:
                out.append(ln)
    return out


def lumped_holders(model):
    """The link each of ``model``'s lumped links is folded into.

    The URDF writer folds a lumped link into its fixed parent, and a
    parent that is lumped itself on into its own.

    Parameters
    ----------
    model : RobotModel

    Returns
    -------
    dict
        ``{lumped link name: name of the link that holds it}``, both
        component link names.
    """
    lumped = set(getattr(model, "lumped_links", None) or ())
    fixed_up = {j.child: j.parent for j in model.joints
                if j.jtype == "fixed"}
    out = {}
    for link in lumped:
        holder = link
        while holder in lumped and holder in fixed_up:
            holder = fixed_up[holder]
        out[link] = holder
    return out


def fixed_rows(group):
    """Directed fixed rows holding a group's riders to its carrier.

    Parameters
    ----------
    group : RigidGroup
        The group, its members named by component.

    Returns
    -------
    list of dict
        One unnamed fixed row per rider, from the carrier, in the shape of
        ``model.resolve_directed``'s rows.
    """
    return [{"name": None, "parent": group.carrier, "child": m,
             "type": "fixed", "lower": None, "upper": None,
             "axis_point": None, "axis_dir": None, "mimic": None,
             "effort": None, "velocity": None, "dynamics": None,
             "safety": None, "calibration": None}
            for m in group.riders]
