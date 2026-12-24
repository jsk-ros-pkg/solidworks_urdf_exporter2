"""Read joints.yaml as a document that keeps its comments."""





# --- joints.yaml edits ---------------------------------------------------------
# Every write goes through sw2robot.exporter.jointsdoc.JointsDoc: an edit
# splices the text inside the spans the YAML parser reports, so comments,
# alignment and every line the edit does not touch stay as they were.  The
# helpers below hold the editor's own rules on top of it; a handler parses
# the file once, applies its edits and hands ``doc.text`` to commit.edit_package.

def _parse_doc(txt):
    """The joints.yaml text ``txt`` as a
    :class:`sw2robot.exporter.jointsdoc.JointsDoc`.

    Raises
    ------
    sw2robot.exporter.jointcfg.ConfigError
        The text is not a joint config the editor can edit (not YAML, a
        repeated key, a root that is not a block mapping).
    """
    from sw2robot.exporter.jointsdoc import JointsDoc

    return JointsDoc.parse(txt)


def _read_cfg(txt):
    """The joint config of ``txt`` for a read-only panel, ``{}`` when it
    does not load (as the other ``_read_*`` helpers here do: a panel shows
    nothing for a file the editor cannot read, and an edit of that file is
    refused with the reason)."""
    from sw2robot.exporter import jointcfg as _jointcfg
    try:
        cfg = _jointcfg.loads(txt or "")
    except Exception:
        return {}
    return cfg if isinstance(cfg, dict) else {}


def _set_number_override(doc, mapkey, key, value):
    """Set or remove ``mapkey: {key: value}``, the shape ``densities:`` and
    ``masses:`` share.

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml, edited in place.
    mapkey : str
        The top-level mapping; a new one goes at the top of the file, and
        one left empty is removed.
    key : str
        The component.
    value : float or None
        The number; None (or 0) removes the entry.  Written with ``.10g``:
        the ``:g`` default of 6 significant figures silently rounded
        precise target masses.
    """
    from sw2robot.exporter.jointsdoc import format_number

    if value:
        doc.set_map_entry(mapkey, key, format_number(value, ".10g"),
                          at="start")
    else:
        doc.remove_map_entry(mapkey, key)


# --- build variants (sub-assembly mode) --------------------------------------
# The sub-assembly view is a build variant (exporter.variant): the same model
# with CAD sub-assemblies turned into single links.  Every panel row reads the
# variant's plan, and every choice is saved into the joint config's
# `variants:` section, which the normal build never reads.

def _yaml_config(txt):
    """The joint config mapping of ``txt``; ValueError when it is not one."""
    import yaml as _yaml

    from sw2robot.exporter import jointcfg as _jointcfg

    try:
        cfg = _jointcfg.loads(txt or "") or {}
    except (_yaml.YAMLError, _jointcfg.ConfigError) as e:
        raise ValueError(f"invalid joints.yaml: {e}") from e
    if not isinstance(cfg, dict):
        raise ValueError("invalid joints.yaml: document root must be a mapping")
    return cfg
