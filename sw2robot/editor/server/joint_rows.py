"""The rows of joints.yaml, matched to the joints of the built URDF."""
import contextlib
import os
import re

from sw2robot.exporter.instance_tree import (
    instanced_file,
)
from sw2robot.exporter.joint_types import URDF_JOINT_TYPES, takes_axis
from sw2robot.exporter.namecfg import name_map, shown_name
from sw2robot.exporter.names import (
    config_names,
)

from .joint_values import (
    _PHYS_ELEMS,
)
from .package import (
    _parse_urdf,
)
from .yamldoc import (
    _yaml_config,
)


def _subassembly_member_links(model, name):
    from sw2robot.exporter.variant import subassembly_member_links

    return subassembly_member_links(model, name)


def _canonical_tree_payload(graph, yml_txt="", meshes_dir=None):
    """The fully expanded tree and each top-level CAD sub-assembly's links,
    internal joints and boundary joints in it (the variant's source).
    ``meshes_dir`` is the package's meshes, as the variant build passes
    them: a mirrored limb is made only with them."""
    from sw2robot.exporter.variant import expanded_model

    model = expanded_model(graph, _yaml_config(yml_txt),
                           meshes_dir=meshes_dir)
    joints = [{"name": j.name, "parent": j.parent, "child": j.child,
               "type": j.jtype} for j in model.joints]
    subassemblies = []
    for c in getattr(graph, "components", []) or []:
        if not instanced_file(c):
            continue
        members = _subassembly_member_links(model, c.name)
        inside = set(members)
        subassemblies.append({
            "name": c.name, "link_name": c.link_name, "path": c.part_path,
            "member_links": members,
            "member_components": [x.name for x in model.components
                                  if x.link_name in inside],
            "internal_joints": [j for j in joints if j["parent"] in inside
                                and j["child"] in inside],
            "boundary_joints": [j for j in joints
                                if (j["parent"] in inside)
                                != (j["child"] in inside)],
        })
    subassemblies.sort(key=lambda x: x["name"])
    return {
        "base_link": model.base_link,
        "links": [{"name": c.name, "link_name": c.link_name}
                  for c in model.components],
        "joints": joints,
        "subassemblies": subassemblies,
    }


def _tree_rows_payload(base_link, links, joints):
    """Flatten a link/joint tree into display rows for preview UIs."""
    link_info = {l["link_name"]: l for l in links}
    by_parent = {}
    child_links = set()
    for j in joints:
        by_parent.setdefault(j["parent"], []).append(j)
        child_links.add(j["child"])
    for rows in by_parent.values():
        rows.sort(key=lambda j: (j["child"], j["name"]))

    roots = []
    if base_link in link_info:
        roots.append(base_link)
    roots.extend(sorted(ln for ln in link_info
                        if ln not in child_links and ln != base_link))

    out, seen = [], set()

    def walk(link, depth, parent=None, joint=None):
        if link in seen:
            return
        seen.add(link)
        info = link_info.get(link, {})
        out.append({
            "link": link,
            "name": info.get("name", link),
            "depth": depth,
            "parent": parent,
            "joint": joint.get("name") if joint else None,
            "source_joint": joint.get("source_name") if joint else None,
            "joint_type": joint.get("type") if joint else "root",
            "collapsed": bool(info.get("collapsed")),
            "member_links": info.get("member_links", []),
            "root": joint is None,
        })
        for child_joint in by_parent.get(link, []):
            walk(child_joint["child"], depth + 1, link, child_joint)

    for root in roots:
        walk(root, 0)
    for link in sorted(link_info):
        if link not in seen:
            walk(link, 0)
    return out


def _row_by_child(doc, child, live=None):
    """The last ``joints:`` row of ``doc`` whose child is ``child`` (as the
    row spells it), or None.

    With ``live`` (the positions of the rows the build makes a joint of,
    :func:`_live_rows`), a row that is not one of them is None too: its
    parent is gone (excluded, say) and the build skips it ("did not match
    links"), so an edit saved in it would answer as applied and change
    nothing.

    With ``live``, a child whose joint the build made without a row (a
    part no row names, fixed to its parent) gets one: the row
    ``parent -> child``, fixed, is added to ``doc`` (the parent the build
    hung it on, the axis the CAD gives), so every row edit -- type, range,
    physics, mimic, flip -- keeps its value in it.  Undo takes the file
    back without it.

    A row into a sub-assembly ``expand:`` opens names the sub-assembly's
    link while the build binds its joint to a part inside
    (``model._bind_expanded``); with ``live``, ``child`` naming that part
    finds the row that made its joint (:attr:`_LiveRows.child_rows`).

    With ``live``, that map is asked first: a row the build turned around
    to reach the base (``Joint.sense_reversed``) writes the link of the
    joint's parent as its ``child:``, so the row naming ``child`` made the
    joint on the link's other side, and is never the row of ``child``.
    """
    child_rows = getattr(live, "child_rows", {}) if live is not None else {}
    at = child_rows.get(str(child)) if child else None
    if at is not None:
        row = doc.row_at(at)
    else:
        row = doc.row(child=child) if child else None
        if _row_reversed(row, live):
            # turned, its child: is the parent of the joint it made
            return None
    if row is None and live is not None and child:
        # a joint the build made for a part no row names (fixed to its
        # parent, model._unlisted_parents): the edit adds its row
        parent = getattr(live, "unlisted", {}).get(str(child))
        if parent is not None:
            return doc.add_row(parent, child)
    if row is None or live is None:
        return row
    return row if row.index in live else None


def _row_reversed(row, live):
    """Whether the build read ``row`` the other way round
    (``Joint.sense_reversed``): a value with a sign the page shows for its
    joint is then written negated (a range negated and swapped)."""
    return (row is not None and live is not None
            and row.index in getattr(live, "reversed_rows", ()))


class _LiveRows(set):
    """The positions of the live rows (:func:`_live_rows`), with
    ``child_rows``: ``{child link: position}`` of the row each joint was
    built from, a mirrored limb's joints left out (they have no row of
    their own to keep an edit in), and ``reversed_rows``: the positions of
    the rows the build read the other way round, ``reversed_joints`` the
    names of the joints built from them; ``source_rows``: ``{position:
    keys}`` of the joint values (effort, velocity, mimic) a source besides
    joints.yaml states for the joint each row made, as the build decided
    them (``Joint.source_stated``); ``unlisted``: ``{child link: parent
    link}`` of the joints the build made for a part no row names, between
    two parts' links (no frame, no mirrored copy)."""

    def __init__(self, rows, child_rows, reversed_rows=(),
                 reversed_joints=(), source_rows=None, unlisted=None):
        super().__init__(rows)
        self.unlisted = dict(unlisted or {})
        self.child_rows = child_rows
        self.reversed_rows = set(reversed_rows)
        self.reversed_joints = set(reversed_joints)
        self.source_rows = dict(source_rows or {})


def _source_stated(row, live):
    """The keys of :data:`~sw2robot.exporter.jointcfg.SOURCE_VALUES` the
    source of the joint ``row`` made states (the build's
    ``Joint.source_stated``, read from its link table); empty without a
    build to ask."""
    if row is None or live is None:
        return frozenset()
    return frozenset(getattr(live, "source_rows", {}).get(row.index, ()))


def _live_rows(pkg_dir, yml_txt):
    """The positions in ``joints:`` of the rows the build makes a joint of
    from ``pkg_dir``'s graph.json with the joints.yaml text ``yml_txt``
    (``Joint.row``), or None without a graph.json (then every row counts);
    a :class:`_LiveRows`.

    They are read from the link table the build wrote
    (:mod:`sw2robot.exporter.link_table`) when ``yml_txt`` is the joints.yaml
    that build read, else the table is made again from ``yml_txt`` with the
    same function (with no URDF built yet too)."""
    from sw2robot.exporter.link_table import (
        config_digest,
        inputs_current,
        package_table,
        rebuilt_table,
    )
    from sw2robot.exporter.names import built_urdf_path

    if not os.path.exists(os.path.join(pkg_dir, "graph.json")):
        return None
    urdf = built_urdf_path(pkg_dir)
    table = package_table(pkg_dir, urdf) if urdf else None
    if not table or table.get("config") != config_digest(yml_txt) \
            or not inputs_current(table, pkg_dir):
        # the build read another joints.yaml (or wrote a template after),
        # or another graph.json
        table = rebuilt_table(pkg_dir, urdf, yml_txt) or {}
    mirrored = {e.get("key") for e in (table.get("links") or {}).values()
                if e.get("mirrored_from")}
    turned = {n for n, j in (table.get("joints") or {}).items()
              if j.get("row") is not None and j.get("reversed")}
    joints = (table.get("joints") or {}).values()
    keys = {e.get("key") for e in (table.get("links") or {}).values()}
    return _LiveRows(
        {j["row"] for j in joints if j.get("row") is not None},
        {j["child"]: j["row"] for j in joints
         if j.get("row") is not None and j["child"] not in mirrored},
        {j["row"] for j in joints
         if j.get("row") is not None and j.get("reversed")}, turned,
        {j["row"]: frozenset(j.get("source") or ()) for j in joints
         if j.get("row") is not None},
        {j["child"]: j["parent"] for j in joints
         if j.get("row") is None and j.get("parent") in keys
         and j["child"] in keys and j["child"] not in mirrored
         and j["parent"] not in mirrored})


def _flip_joint_in_yaml(doc, child, joint_names, live=None):
    """Toggle ``flip_axis`` on the row whose child is ``child`` and convert
    what the file stores in the joint's + sense, so the next build
    reverses the joint: axis negated, range swapped and negated, followers'
    mimic re-signed, frame kept.  Self-inverse.

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml, edited in place.
    child : str
        The row's ``child:``.
    joint_names : set of str
        The names a follower's ``mimic: joint:`` may use for this joint;
        those followers are re-signed too (see
        :meth:`~sw2robot.exporter.jointsdoc.JointsDoc.reverse_sense`).

    Returns
    -------
    bool
        Whether the row was found.

    Raises
    ------
    sw2robot.exporter.jointsdoc.JointsDocError
        A value to convert is not a plain number.
    """
    row = _row_by_child(doc, child, live)
    if row is None:
        return False
    # and every follower whose master resolves to this row (its id, the
    # pair written the other way round, a display name)
    doc.reverse_sense(row, set(joint_names) | doc.followers(row))
    doc.toggle_flip_axis(row)
    return True


class SourceValueKept(ValueError):
    """An edit empties an effort / velocity the joint's source states: a
    row without it takes the source's (jointcfg.over_source), so the value
    stays; the editor refuses the edit with HTTP 409 and says so."""

    def __init__(self, child, keys):
        self.child, self.keys = child, tuple(keys)
        super().__init__(
            f"'{child}': {' and '.join(self.keys)} "
            f"{'comes' if len(self.keys) == 1 else 'come'} from the "
            "source (a declared joint or the SW2URDF configuration) and "
            "stays when emptied; enter a value to override it")


class _UnsavedJointEdit(ValueError):
    """A joint edit joints.yaml has no row to keep (a joint ``mirror_limbs:``
    generates); the editor refuses it with HTTP 409, as it refuses such a
    limit, physics or mimic edit (:func:`_unsaved_joint_edits`)."""


def _flip_in_package_yaml(doc, urdf_txt, joint_name, pkg_dir=None,
                          live=None):
    """Record a flip of the served URDF's movable joint ``joint_name`` in
    ``doc`` (see :func:`_flip_joint_in_yaml`); nothing for a fixed joint or
    one the URDF does not have.  Raises :class:`_UnsavedJointEdit` for a
    movable joint that has no row to record the flip in."""
    m = re.search(r'<joint\b[^>]*\bname="' + re.escape(joint_name)
                  + r'"[^>]*>(.*?)</joint>', urdf_txt, re.DOTALL)
    if not m:
        return
    head = m.group(0)[:m.group(0).index(">") + 1]
    tm = re.search(r'\btype="([^"]*)"', head)
    cm = re.search(r'<child\b[^>]*\blink="([^"]*)"', m.group(1))
    if not cm or not tm or not takes_axis(tm.group(1)):
        return
    # the names of the doc as edited so far, without reading its text again
    cfg = doc.data
    child = config_names(cfg, pkg_dir).link_row_refs.get(
        cm.group(1), cm.group(1))
    key = config_names(cfg).joint_keys.get(joint_name, joint_name)
    if not _flip_joint_in_yaml(doc, child, {joint_name, key}, live):
        # flipping only the URDF would be undone by the next rebuild
        raise _UnsavedJointEdit(f"'{joint_name}' has no joints.yaml entry "
                                f"(child '{child}'), so its flip could not "
                                f"be saved")


def _model_parts(pkg_dir, txt):
    """The names a ``base:`` can give: each part's component and link name
    in the model built from ``pkg_dir``'s graph.json with the joints.yaml
    text ``txt`` (the parts of an expanded sub-assembly included).

    Returns
    -------
    set of str
    """
    return _part_names(_built_model(pkg_dir, txt))


def _built_model(pkg_dir, txt):
    """The model built from ``pkg_dir``'s graph.json with the joints.yaml
    text ``txt`` (its log swallowed)."""
    import io as _sio

    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState

    gs = GraphState.load(os.path.join(pkg_dir, "graph.json"))
    with contextlib.redirect_stdout(_sio.StringIO()):  # model log
        return build_model(gs, config=_yaml_config(txt) or {},
                           meshes_dir=os.path.join(pkg_dir, "meshes"))


def _part_names(model):
    """Each part's component and link name in ``model``."""
    # a mirrored limb's copy is made by the build, not a part
    parts = [c for c in model.components
             if not getattr(c, "mirrored_from", None)]
    return {c.name for c in parts} | {c.link_name for c in parts}


def frames_riding_on(model, names):
    """The frame links of ``model`` (a ``ports:`` entry, a CAD coordinate
    system, any link the build makes for a part) whose carrying part --
    through other frames too -- is one of ``names`` (component or link
    names).  Those go with their part when it is excluded.

    Returns
    -------
    set of str
        The frames' link names.
    """
    link_of = {c.name: c.link_name for c in model.components}
    taken = {link_of.get(n, n) for n in names} & set(link_of.values())
    parent = {p.name: p.parent_link for p in model.ports}
    out = set()
    for frame in parent:
        seen, at = set(), frame
        while at in parent and at not in seen:
            seen.add(at)
            at = parent[at]
        if at in taken:
            out.add(frame)
    return out


def _model_root(pkg_dir, txt):
    """The names (component and link name) of the root part of the model
    built from ``pkg_dir``'s graph.json with the joints.yaml text ``txt``.

    Returns
    -------
    set of str
    """
    import io as _sio

    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState

    gs = GraphState.load(os.path.join(pkg_dir, "graph.json"))
    with contextlib.redirect_stdout(_sio.StringIO()):  # model log
        model = build_model(gs, config=_yaml_config(txt) or {},
                            meshes_dir=os.path.join(pkg_dir, "meshes"))
    children = {j.child for j in model.joints}
    return {n for c in model.components if c.link_name not in children
            for n in (c.name, c.link_name)}


def _port_names(doc):
    """``[(link name, joint name)]`` of each ``ports:`` entry of ``doc``,
    named as the URDF writer names them (``urdf_writer._port_xml``): the
    entry's ``name`` (default ``dummy_link``, ``dummy_link2``, ...) and its
    ``joint_name`` (default ``dummy_joint`` plus the link name's suffix)."""
    from sw2robot.exporter.sectioncfg import port_names

    return port_names(doc.data)


def _port_named(doc, kind, name):
    """The position in ``ports:`` of the port whose link (``kind`` link) or
    joint (``kind`` joint) the URDF names ``name``, or None."""
    at = 0 if kind == "link" else 1
    return next((i for i, names in enumerate(_port_names(doc))
                 if names[at] == name), None)


def _rename_port(doc, i, kind, new):
    """Give port ``i``'s link or joint the name ``new`` (None: back to the
    default) in its ``ports:`` entry.  Renaming the link keeps the joint's
    name: a joint named after the link by default is written out first."""
    if kind == "link":
        if new is not None and not ((doc.data or {}).get("ports")[i]
                                    or {}).get("joint_name"):
            doc.set_value(("ports", i, "joint_name"), _port_names(doc)[i][1])
        key = "name"
    else:
        key = "joint_name"
    if new is None:
        if doc.has(("ports", i, key)):
            doc.delete(("ports", i, key))
    else:
        doc.set_value(("ports", i, key), new)


def _repoint_mimic_masters(doc, names):
    """Rewrite each row's ``mimic: joint:`` master found in ``names``.

    The editor stores a mimic's master by joint key, which a rename does not
    change.  An older config may still hold the master's URDF (display) name;
    this turns such a value into the key before a rename or a reset moves the
    display name away from it.  Block and flow ``mimic:`` alike; only the
    master's value is rewritten.

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml, edited in place.
    names : dict
        Old master name -> new master name.

    Returns
    -------
    int
        How many masters were rewritten.
    """
    from sw2robot.exporter.jointsdoc import JOINTS_KEY

    count = 0
    if not names:
        return count
    for row in doc.rows():
        mimic = row.data.get("mimic") if row.data else None
        if not isinstance(mimic, dict):
            continue
        old = mimic.get("joint")
        if isinstance(old, str) and old in names:
            doc.set_value((JOINTS_KEY, row.index, "mimic", "joint"),
                          str(names[old]))
            count += 1
    return count


def _mimic_masters(doc):
    """``{row key: master's row key}`` of the ``joints:`` rows of ``doc``
    with a mimic, and the :class:`~sw2robot.exporter.jointref.JointIndex`
    the masters were looked up in.

    Read from the rows, not the built URDF: the build drops a mimic on a
    ring, so the URDF does not show it.  A master that names no row is
    kept as written.
    """
    from sw2robot.exporter.jointref import JointIndex
    rows = [r for r in doc.rows() if r.data is not None]
    index = JointIndex.from_rows([r.data for r in rows],
                                 name_map(doc.data, "joint_names"))
    out = {}
    for r in rows:
        m = r.data.get("mimic")
        if r.key is None or not isinstance(m, dict) or not m.get("joint"):
            continue
        out[str(r.key)] = index.match(str(m["joint"])).key or str(m["joint"])
    return out, index


def _mimic_ring_rows(doc):
    """The rows of ``doc`` whose mimic is on a ring of mimic masters (the
    build drops those mimics, so only joints.yaml still shows them):
    ``{row key: ring}``, each ring in mimic order, as
    :func:`sw2robot.exporter.modelparts.loops.mimic_rings` finds it."""
    from sw2robot.exporter.modelparts.loops import mimic_rings
    out = {}
    for ring in mimic_rings(_mimic_masters(doc)[0]):
        for k in ring:
            out[k] = ring
    return out


def _mimic_ring_links(yml_txt, jid_of):
    """``{child link: ring}`` of the joints whose mimic in the joints.yaml
    text ``yml_txt`` is on a ring (:func:`_mimic_ring_rows`), each ring
    by the names the page shows; ``jid_of`` is ``{child link: joint id}``.
    Empty for text the editor cannot read."""
    from sw2robot.exporter.jointcfg import ConfigError

    from .yamldoc import _parse_doc
    try:
        doc = _parse_doc(yml_txt) if yml_txt else None
    except ConfigError:
        doc = None
    if doc is None:
        return {}
    rings = _mimic_ring_rows(doc)
    return {c: [str(shown_name(doc.data, "joint_names", k))
                for k in rings[jid]]
            for c, jid in jid_of.items() if jid in rings}


def _set_mimic_yaml(doc, child, master, multiplier, offset, clear, poly=None,
                    live=None):
    """Set or remove the ``mimic:`` of the row whose ``child:`` is the
    component ``child``.

    ``master`` is stored verbatim: give the driver's joint key
    (``parent__child``, the key ``joint_names:`` uses), which the build maps
    to the emitted name, so the reference follows the driver through a
    rename.  An existing mimic (block or flow) is updated in place; a new
    one goes after the row's ``type:`` / limits.

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml, edited in place.
    child : str
        The row's ``child:``.
    master : str
        The driver's joint key.
    multiplier, offset : float
        ``q = multiplier * q_master + offset``.
    clear : bool
        Remove the row's mimic instead.
    poly : sequence of float, optional
        Polynomial coefficients, highest power first.

    Returns
    -------
    bool
        Whether the row was found.

    Raises
    ------
    sw2robot.exporter.modelparts.loops.MimicRingError
        When ``master`` already follows this row's joint, directly or
        through others, or is it; ``doc`` is left unchanged.
    """
    row = _row_by_child(doc, child, live)
    if row is None:
        return False
    if clear or not master:
        doc.clear_mimic(row, stated="mimic" in _source_stated(row, live))
    else:
        from sw2robot.exporter.model import _negated_mimic
        m = {"multiplier": multiplier, "offset": offset,
             "poly": list(poly) if poly else None}
        # written so the build turns it back: this joint's value turned
        # (-q = f(q_master)), the master's (q = f(-q_master)), or both
        if _row_reversed(row, live):
            m = _negated_mimic(m, follower=False)
        if str(master) in getattr(live, "reversed_joints", ()):
            m = _negated_mimic(m, follower=True)
        multiplier, offset, poly = m["multiplier"], m["offset"], m["poly"]
        from sw2robot.exporter.modelparts.loops import check_mimic_ring
        masters, index = _mimic_masters(doc)
        check_mimic_ring(masters, row.key,
                         index.match(str(master)).key or str(master))
        doc.set_mimic(row, master, multiplier, offset,
                      poly=list(poly) if poly else None)
    return True


def _rot_z_to(zdir):
    """3x3 minimal (shortest-arc) rotation taking +Z onto ``unit(zdir)``: an
    already +Z-aligned vector yields identity, an antiparallel one a 180° flip
    about X.  Shared by the root align (/api/set_root_pose) and ports."""
    import numpy as np
    from skrobot.coordinates.math import rotation_matrix_from_vectors
    z = np.asarray(zdir, float)
    nz = np.linalg.norm(z)
    if nz < 1e-12:
        return np.eye(3)
    z = z / nz
    # keep the historical antiparallel choice (flip about X; skrobot would
    # pick a flip about Y) so existing port/root frames reproduce exactly
    if z[2] < -1.0 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    return rotation_matrix_from_vectors([0.0, 0.0, 1.0], z)


def _zdir_to_rpy(zdir):
    """``_rot_z_to`` expressed as roll/pitch/yaw, for a port's fixed-joint
    origin (+Z = outgoing connector axis)."""
    import numpy as np

    from sw2robot.exporter.geometry import matrix_to_xyz_rpy
    M = np.eye(4)
    M[:3, :3] = _rot_z_to(zdir)
    _, rpy = matrix_to_xyz_rpy(M)
    return list(rpy)


def _unsaved_joint_edits(pkg_dir, urdf_rel, children, what):
    """The joint edits joints.yaml has no row to keep, and why.

    The limit, physics and mimic edits keep the value in the joint's
    joints.yaml row and rebuild.  A joint without a row (one
    ``mirror_limbs:`` generates) has nowhere to keep it, so such an edit is
    refused with this message, as a flip is (:func:`_flip_in_package_yaml`).

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        The package and its served URDF.
    children : list of str
        The URDF child links of the edits whose joints.yaml part found no
        row.
    what : str
        What the edit sets ("limits", "physics", "mimic").

    Returns
    -------
    dict
        ``{child: message}`` for each of ``children`` that is a joint of the
        served URDF; the others are simply not matched.
    """
    parsed = _parse_urdf(pkg_dir, urdf_rel)
    by_child = {j["child_link"]: j["name"]
                for j in (parsed or {}).get("joints", [])}
    return {c: f"'{by_child[c]}' has no joints.yaml entry (child '{c}'), "
               f"so its {what} could not be saved"
            for c in children if c in by_child}


def _joint_type_refusal(served, children, applies, what):
    """Why an edit cannot apply to the joints of ``children``, or None.

    A range belongs to a revolute or prismatic joint and the actuator and
    physics fields to a movable one; joints.yaml would keep the value in
    the row of a joint of another type while the served URDF has no place
    for it, so the edit is refused before anything is written.

    Parameters
    ----------
    served : (dict, dict)
        ``(by_name, by_child)`` of the served URDF's ``<joint>`` elements
        (``routes_joints._served``).
    children : list of str
        The URDF child links the edit names.
    applies : callable
        Whether the edit applies to a joint type: a question of
        ``exporter/joint_types.py`` (``has_range``, ``is_single_dof``).
    what : str
        What the edit sets ("a range", "physics").

    Returns
    -------
    str or None
        The message; None when the edit applies to every joint found
        (children with no joint are left to be reported as not matched).
    """
    by_child = served[1]
    bad = [by_child[c] for c in children
           if c in by_child and not applies(by_child[c].get("type"))]
    if not bad:
        return None
    types = " or ".join(t for t in URDF_JOINT_TYPES if applies(t))
    return "; ".join(f"'{j.get('name')}' is {j.get('type')}: {what} needs a "
                     f"{types} joint" for j in bad)


def _set_joint_physics_yaml(doc, child, phys, live=None):
    """Set the physics fields ``phys`` names in the row whose ``child:`` is
    ``child``, preserving the row's other keys and comments.

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml, edited in place.
    child : str
        The row's ``child:``.
    phys : dict
        The fields the edit changes, in the editor's flat names
        (``effort``, ``velocity``, ``damping``, ``cal_rising`` ...; see
        :data:`_PHYS_ELEMS`).  A None field removes it, a field not given
        is kept; an element (``dynamics`` ...) left without a field is
        removed.

    Returns
    -------
    int
        1 when the row was found, else 0.
    """
    from sw2robot.exporter.jointcfg import (
        CALIBRATION_RANGE,
        SAFETY_RANGE,
        turned_range,
    )
    row = _row_by_child(doc, child, live)
    if row is None:
        return 0
    held = [k for k in ("effort", "velocity")
            if k in phys and phys[k] is None
            and k in _source_stated(row, live)]
    if held:
        raise SourceValueKept(child, held)
    # a reversed row is written the other way round, as the build reads it
    # back: turn what it has to the joint's sense, merge, turn back
    turn = ({"safety_controller": SAFETY_RANGE,
             "calibration": CALIBRATION_RANGE}
            if _row_reversed(row, live) else {})
    keys = {k: phys[k] for k in ("effort", "velocity") if k in phys}
    for tag, pairs in _PHYS_ELEMS:
        sent = {a: phys[k] for a, k in pairs if k in phys}
        if not sent:
            continue
        have = row.data.get(tag)
        have = dict(have) if isinstance(have, dict) else {}
        if tag in turn:
            have = turned_range(have, turn[tag]) or {}
        merged = {a: v for a, v in {**have, **sent}.items()
                  if v is not None} or None
        if tag in turn:
            merged = turned_range(merged, turn[tag])
        keys[tag] = merged
    doc.set_physics(row, **keys)
    return 1


def _set_joint_limit(doc, child, lower, upper, continuous, live=None,
                     jtype=None):
    """Set the range of the row whose ``child:`` is ``child``.

    ``continuous`` sets ``type: continuous`` (its ``# mates: ...`` comment
    kept) and removes the row's ``lower:`` / ``upper:`` wherever they sit;
    otherwise the type is kept and the row gets exactly one pair (see
    :meth:`~sw2robot.exporter.jointsdoc.JointsDoc.set_limits`: a pair the
    row has is rewritten where it is, a stray single key goes).

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml, edited in place.
    child : str
        The row's ``child:``.
    lower, upper : float
        The range (rad or m).
    continuous : bool
        Make the joint continuous instead.
    jtype : str, optional
        The type the row gets with its range (see
        :func:`~.joint_values._range_type`); None keeps it.

    Returns
    -------
    int
        1 when the row was found and has a ``type:``, else 0.
    """
    row = _row_by_child(doc, child, live)
    if row is None or "type" not in row.data:
        return 0
    if continuous:
        doc.set_type(row, "continuous")
        doc.clear_limits(row)
    else:
        if _row_reversed(row, live):
            # the row is written the other way round: the build turns
            # its range to the joint's sense again
            lower, upper = -upper, -lower
        if jtype is not None and row.data.get("type") != jtype:
            doc.set_type(row, jtype)
        doc.set_limits(row, lower, upper)
    return 1
