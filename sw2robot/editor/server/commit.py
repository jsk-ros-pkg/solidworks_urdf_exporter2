"""Write joints.yaml, rebuild, and put it back when the build refuses it."""
import os
import re

from sw2robot._text_io import (
    open_lf,
)
from sw2robot.exporter.jointcfg import (
    ConfigError,
)

# undo/redo: every persistent edit is a joints.yaml rewrite, so history is
# simply labelled snapshots of the yaml text, per package
_history = {}     # pkg_dir -> {"undo": [(label, text)], "redo": [...]}


def _hist(pkg_dir):
    return _history.setdefault(pkg_dir, {"undo": [], "redo": []})


def _snapshot(pkg_dir, yml, label):
    try:
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
    except OSError:
        return
    h = _hist(pkg_dir)
    h["undo"].append((label, txt))
    del h["undo"][:-50]
    h["redo"].clear()


class JointsYamlRefused(Exception):
    """An editor write that would have left joints.yaml broken.

    ``do_POST`` answers it with HTTP 409 and the problems; the file is left
    as it was.

    Parameters
    ----------
    problems : list of str
        The problems the write would have introduced.
    """

    def __init__(self, problems):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


def _urdf_joint_names(path):
    """Joint names of the URDF at ``path``; empty when it cannot be read."""
    try:
        with open(path, encoding="utf-8") as f:
            txt = f.read()
    except OSError:
        return set()
    return set(re.findall(r'<joint\b[^>]*?\bname="([^"]*)"', txt))


def _commit_yaml(pkg_dir, yml, new_text, label, urdf_rel=None):
    """Write ``new_text`` to joints.yaml unless it adds a problem.

    The text must load without a duplicate key and pass
    :func:`sw2robot.exporter.jointcfg.validate`.  Only problems the current
    file does not already have count, so a legacy file with one stays
    editable; an edit that introduces one is refused before anything is
    written.  Otherwise the current text goes onto the undo stack
    (:func:`_snapshot`) and ``new_text`` is written.

    Parameters
    ----------
    pkg_dir : str
        The package directory (keys the undo history).
    yml : str
        Path of the joints.yaml.
    new_text : str
        The edited joints.yaml text.
    label : str
        Undo-history label of the edit.
    urdf_rel : str, optional
        The served URDF, relative to ``pkg_dir``.  Its joint names count as
        valid ``mimic`` masters (joints a mirrored limb or an expanded
        sub-assembly adds have no row of their own).

    Raises
    ------
    JointsYamlRefused
        ``new_text`` has a problem the current file does not.
    """
    _check_yaml(pkg_dir, yml, new_text, urdf_rel)
    _snapshot(pkg_dir, yml, label)
    with open_lf(yml) as f:
        f.write(new_text)


def _rebuild(pkg_dir, yml):
    """Build the package with its joints.yaml (the editor's rebuild)."""
    from sw2robot.exporter.export import build
    build(pkg_dir, config_path=yml, check_geometry=False)


def _restore_yaml(pkg_dir, yml, text, history):
    """Put back joints.yaml ``text`` and the undo/redo ``history`` an edit
    found, then rebuild so the served URDF is that file's again.

    Parameters
    ----------
    pkg_dir : str
    yml : str
    text : str
        The joints.yaml text before the edit.
    history : dict
        ``{"undo": [...], "redo": [...]}`` copied before the edit.

    Returns
    -------
    bool
        Whether the restored joints.yaml built.
    """
    with open_lf(yml) as f:
        f.write(text)
    h = _hist(pkg_dir)
    h["undo"][:] = history["undo"]
    h["redo"][:] = history["redo"]
    try:
        _rebuild(pkg_dir, yml)
    except Exception as e:
        print(f"[sw2robot.web] the restored joints.yaml did not build "
              f"either: {e!r}")
        return False
    return True


def _rebuilt_joints(pkg_dir, urdf_rel):
    """The served URDF's joints, by name and by child link.

    The edit handlers judge what they report as applied from this: the URDF
    the build made of the saved joints.yaml, never a value they wrote into
    the URDF themselves.

    Returns
    -------
    (dict, dict)
        ``{joint name: <joint> element}`` and ``{child link: <joint>
        element}``; both empty when the URDF cannot be read.
    """
    import xml.etree.ElementTree as ET

    try:
        root = ET.parse(os.path.join(pkg_dir, urdf_rel)).getroot()
    except (OSError, ET.ParseError):
        return {}, {}
    return _joints_of(root)


def _joint_frames_reply(by_name):
    """What a joint-type edit answers about the served URDF's joints.

    A fixed <-> movable flip can move the child's frame (the build aligns a
    moving joint's frame with its axis), and with it the origins of the
    joints below, and it gives a joint the range and physics the file
    holds for it.  The editor applies the flip in its live model and takes
    both from here, so it never works out for itself what the build made.

    Parameters
    ----------
    by_name : dict
        ``{joint name: <joint> element}`` of the served URDF.

    Returns
    -------
    dict
        ``origins``: joint name -> ``{xyz, rpy, axis}``; ``joints``: joint
        name -> the ``<joint>`` element as URDF text.
    """
    import xml.etree.ElementTree as ET

    origins, joints = {}, {}
    for jn, j in by_name.items():
        o, ax = j.find("origin"), j.find("axis")
        origins[jn] = {
            "xyz": "0 0 0" if o is None else o.get("xyz", "0 0 0"),
            "rpy": "0 0 0" if o is None else o.get("rpy", "0 0 0"),
            "axis": None if ax is None else ax.get("xyz")}
        joints[jn] = ET.tostring(j, encoding="unicode").strip()
    return {"origins": origins, "joints": joints}


def _joints_of(root):
    """``({joint name: <joint>}, {child link: <joint>})`` of a parsed URDF
    root (see :func:`_rebuilt_joints`)."""
    by_name, by_child = {}, {}
    for j in root.findall("joint"):
        by_name[j.get("name")] = j
        ch = j.find("child")
        if ch is not None:
            by_child[ch.get("link")] = j
    return by_name, by_child


def _commit_and_build(pkg_dir, yml, new_text, label, urdf_rel=None,
                      build=None):
    """:func:`_commit_yaml` ``new_text``, then rebuild; when the rebuild
    fails, restore the previous joints.yaml and undo/redo history.

    joints.yaml therefore always holds a config that builds (or the one it
    held before the edit): an edit the build refuses is not kept.

    Parameters
    ----------
    pkg_dir, yml, new_text, label, urdf_rel
        As for :func:`_commit_yaml`.
    build : callable, optional
        The rebuild, called with no argument; the package's plain rebuild
        by default.

    Returns
    -------
    Exception or None
        The rebuild's error, None when it built.

    Raises
    ------
    JointsYamlRefused
        As :func:`_commit_yaml`; or the build refused the edited config
        (a ``ConfigError``: a setting it cannot apply as written, such as
        excluding the part ``base:`` names) while the file before the edit
        built.  Then the edit is at fault, not the server, so it is
        answered as a refusal (HTTP 409) with the build's reason.  A
        ConfigError the file already had is returned like any other build
        error.  joints.yaml is left as it was either way.
    """
    with open(yml, encoding="utf-8") as f:
        old_text = f.read()
    h = _hist(pkg_dir)
    history = {"undo": list(h["undo"]), "redo": list(h["redo"])}
    _commit_yaml(pkg_dir, yml, new_text, label, urdf_rel)
    try:
        if build is None:
            _rebuild(pkg_dir, yml)
        else:
            build()
    except ConfigError as e:
        if _restore_yaml(pkg_dir, yml, old_text, history):
            raise JointsYamlRefused([str(e)]) from e
        return e
    except Exception as e:
        _restore_yaml(pkg_dir, yml, old_text, history)
        return e
    return None


def _check_yaml(pkg_dir, yml, new_text, urdf_rel=None):
    """Refuse ``new_text`` if it adds a problem to joints.yaml; write nothing.

    The check :func:`_commit_yaml` makes, for a handler that must know the
    edit will be kept before it changes anything else.

    Parameters
    ----------
    pkg_dir : str
        The package directory.
    yml : str
        Path of the joints.yaml.
    new_text : str
        The edited joints.yaml text.
    urdf_rel : str, optional
        The served URDF, relative to ``pkg_dir`` (see :func:`_commit_yaml`).

    Raises
    ------
    JointsYamlRefused
        ``new_text`` has a problem the current file does not.
    """
    from collections import Counter

    from sw2robot.exporter import jointcfg as _jointcfg

    known = (_urdf_joint_names(os.path.join(pkg_dir, urdf_rel))
             if urdf_rel else set())
    try:
        with open(yml, encoding="utf-8") as f:
            old_text = f.read()
    except OSError:
        old_text = None
    old = Counter(ident for ident, _ in (
        _jointcfg.text_problems(old_text, known)
        if old_text is not None else ()))
    added = []
    for ident, message in _jointcfg.text_problems(new_text, known):
        if old[ident] > 0:
            old[ident] -= 1
        else:
            added.append(message)
    if added:
        raise JointsYamlRefused(added)
