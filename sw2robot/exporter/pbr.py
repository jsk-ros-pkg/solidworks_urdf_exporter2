"""Metallic / roughness materials for the glTF (``.glb``) export.

A ``.glb`` with no material is, by the glTF spec, a fully rough metal
(``metallicFactor 1, roughnessFactor 1``): that is what every mesh this
package wrote so far looked like in a PBR renderer (Isaac Sim, three.js,
Blender) -- dull grey whatever the CAD said.  The 3DXML SolidWorks writes
does carry a Phong material, but its specular terms are the appearance
defaults on nearly every part (``SpecularCoef 0.5, SpecularExponent 0.216``
across six robots' exports), so they cannot tell chrome from ABS.

What can: the SolidWorks **appearance** applied to the part (a ``.p2m`` under
``data/graphics/materials/<family>/<kind>/<finish>.p2m``, read at extract
time -- see ``model._part_appearance``) and, failing that, the SolidWorks
**material** name (``6061 Alloy``, ``ABS PC``, ...).  Both are keyword
matched here into a small preset table; an explicit per-link override
(``materials:`` in joints.yaml) wins over either.  The result is written as
one glTF material per face colour (``glb_with_materials``), so a two-tone
part keeps its colours and gains a finish.

The presets are ordinary look-dev starting values, not measurements.
"""

from __future__ import annotations

import re

#: ``name -> (metallicFactor, roughnessFactor)``.
PRESETS = {
    "aluminum_satin": (1.0, 0.45),
    "aluminum_brushed": (1.0, 0.35),
    "aluminum_polished": (1.0, 0.15),
    "aluminum_cast": (1.0, 0.65),
    "steel_satin": (1.0, 0.4),
    "steel_polished": (1.0, 0.15),
    "stainless": (1.0, 0.3),
    "chrome": (1.0, 0.08),
    "brass": (1.0, 0.3),
    "copper": (1.0, 0.3),
    "titanium": (1.0, 0.4),
    "gold": (1.0, 0.2),
    "plastic_matte": (0.0, 0.6),
    "plastic_glossy": (0.0, 0.25),
    "rubber": (0.0, 0.85),
    "paint_matte": (0.0, 0.7),
    "paint_gloss": (0.0, 0.2),
    "glass": (0.0, 0.05),
    "wood": (0.0, 0.6),
    "default": (0.0, 0.6),
}

# family keyword -> (preset for a plain/satin finish, preset when polished).
# The Japanese names are SolidWorks' own material library as a Japanese-UI
# install reports it ("6061 合金", "炭素鋼(普通)"): the appearance paths stay
# English, the material names do not.
_FAMILIES = (
    (("chrome", "chromium", "mirror", "クロム"), "chrome", "chrome"),
    (("stainless", "ステンレス"), "stainless", "steel_polished"),
    (("aluminum", "aluminium", "alloy", "anodi", "アルミ", "合金"),
     "aluminum_satin", "aluminum_polished"),
    (("steel", "iron", "aisi", "carbon", "鋼", "鉄"), "steel_satin",
     "steel_polished"),
    (("brass", "bronze", "真鍮", "黄銅", "青銅"), "brass", "brass"),
    (("copper", "銅"), "copper", "copper"),
    (("titanium", "チタン"), "titanium", "titanium"),
    (("gold", "silver", "nickel", "zinc", "tin"), "gold", "gold"),
    (("rubber", "silicone", "epdm", "urethane", "neoprene", "ゴム",
      "シリコン"), "rubber", "rubber"),
    (("glass", "acrylic", "polycarbonate", "pmma"), "glass", "glass"),
    (("wood", "oak", "pine", "mdf", "plywood"), "wood", "wood"),
    (("paint", "powder coat", "enamel"), "paint_matte", "paint_gloss"),
    (("plastic", "abs", "pla", "petg", "nylon", "pa6", "pa12", "pom",
      "delrin", "acetal", "pvc", "pp", "pe ", "polyethylene",
      "polypropylene", "resin", "pet", "ptfe", "teflon", "fiber",
      "fibre", "樹脂", "プラスチック", "ナイロン"), "plastic_matte",
     "plastic_glossy"),
)
_POLISHED = ("polish", "high gloss", "glossy", "shiny", "mirror", "bright",
             "burnished")
_ROUGH = ("matte", "matt", "cast", "sand", "rough", "textured", "blast",
          "low gloss", "soft touch")
_BRUSHED = ("brush", "machined", "turned", "circular")


def _match(text, words):
    t = " " + re.sub(r"[_\-/\\.]+", " ", text.lower()) + " "
    return any(w in t for w in words)


def from_appearance(appearance):
    """Preset name for a SolidWorks appearance path, or None.

    ``appearance`` is the ``.p2m`` path (or the part of it under the
    ``materials`` library folder, which is how the extract records it).
    ``color.p2m`` -- the appearance SolidWorks assigns when only a colour was
    picked -- says nothing about the finish and yields None.
    """
    if not appearance:
        return None
    if is_color_appearance(appearance):
        return None
    return _guess(str(appearance))


def is_color_appearance(appearance):
    """True for ``color.p2m``: a picked colour, which names no finish."""
    base = re.split(r"[/\\]", str(appearance))[-1].lower()
    return base in ("color.p2m", "color")


def from_material(material):
    """Preset name for a SolidWorks material name (``6061 Alloy``), or None."""
    if not material:
        return None
    return _guess(str(material))


def _guess(text):
    for words, plain, polished in _FAMILIES:
        if _match(text, words):
            if _match(text, _POLISHED):
                return polished
            if plain.startswith("aluminum") and _match(text, _ROUGH):
                return "aluminum_cast"
            if plain.startswith("aluminum") and _match(text, _BRUSHED):
                return "aluminum_brushed"
            if plain == "plastic_matte" and _match(text, _POLISHED):
                return "plastic_glossy"
            return plain
    return None


def resolve(appearance=None, material=None, override=None):
    """``{"metallic", "roughness", "preset", "source"}`` for one link.

    Priority: ``override`` (a ``{"metallic":, "roughness":}`` dict, or a
    preset name, or ``{"preset": name}``) > the appearance > the material
    name > ``default``.  A partial override fills the rest from the next
    source down.
    """
    chosen = None
    source = "default"
    if override is not None:
        if isinstance(override, str):
            override = {"preset": override}
        if not isinstance(override, dict):
            raise ValueError("a materials: entry must be a preset name or a "
                             f"{{metallic, roughness}} mapping, not {override!r}")
        preset = override.get("preset")
        if preset is not None and preset not in PRESETS:
            raise ValueError(f"unknown material preset {preset!r} "
                             f"(known: {', '.join(sorted(PRESETS))})")
        chosen = preset
        if chosen:
            source = "override"
    if chosen is None:
        chosen = from_appearance(appearance)
        if chosen:
            source = "appearance"
    if chosen is None:
        chosen = from_material(material)
        if chosen:
            source = "material"
    if chosen is None:
        chosen = "default"
    metallic, roughness = PRESETS[chosen]
    if isinstance(override, dict):
        if override.get("metallic") is not None:
            metallic = float(override["metallic"])
            source = "override"
        if override.get("roughness") is not None:
            roughness = float(override["roughness"])
            source = "override"
    for name, value in (("metallic", metallic), ("roughness", roughness)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be within 0..1, got {value:g}")
    return {"metallic": round(metallic, 4), "roughness": round(roughness, 4),
            "preset": chosen, "source": source}


_PROVENANCE = re.compile(r'(\w+)="([^"]*)"')


def provenance(link):
    """The ``<!-- sw2robot key="value" ... -->`` fields of a URDF ``<link>``
    element (parsed with comments kept), as a dict; ``{}`` when absent."""
    import xml.etree.ElementTree as ET
    out = {}
    for child in link:
        if child.tag is not ET.Comment:
            continue
        text = (child.text or "").strip()
        if text.startswith("sw2robot "):
            out.update(dict(_PROVENANCE.findall(text)))
    return out


# ----------------------------------------------------------- folded parts
#: The provenance fields a folded part carries into its link's blocks: its
#: canonical key (what ``colors:`` / ``materials:`` key on) and what
#: :func:`resolve` reads.
PART_FIELDS = ("part", "material", "appearance")
_GEOMETRY_BLOCKS = ("visual", "collision")


def part_identity(block):
    """The ``<!-- sw2robot part=... -->`` fields of a ``<visual>`` or
    ``<collision>`` block, written by :func:`stamp_parts`.

    Parameters
    ----------
    block : xml.etree.ElementTree.Element
        A ``<visual>`` or ``<collision>`` element parsed with comments kept.

    Returns
    -------
    dict
        ``{"part": name, "material": ..., "appearance": ...}`` (the fields
        the part had), or ``{}`` for a block that was never folded.
    """
    fields = provenance(block)
    return fields if "part" in fields else {}


def stamp_parts(root, part_names=None, link_of=None):
    """Write each link's identity into its own ``<visual>`` / ``<collision>``
    blocks, so it survives the link being folded into another one.

    A link's PBR finish comes from its ``<!-- sw2robot ... -->`` line and its
    ``colors:`` / ``materials:`` entries are keyed by its canonical key (the
    line's ``key=``, else its name); folding moves only the blocks, so each
    block carries a copy of both.  A block stamped by an earlier fold keeps
    its stamp.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The ``<robot>`` element, modified in place.
    part_names : dict or None
        ``{link name: part key}`` for a link whose own part goes by another
        key (a build variant's link, named after its sub-assembly, built on
        one of its parts).  Other links are their own part.
    link_of : dict or None
        ``{link name: key of the link it is a part of}`` for a link that
        is one of the parts of another link (an SW2URDF add-in link of
        several parts): stamped as ``link=``, so that link's entries cover
        it too (:func:`part_keys`).
    """
    import xml.etree.ElementTree as ET
    part_names = part_names or {}
    link_of = link_of or {}
    for link in root.findall("link"):
        name = link.get("name")
        fields = provenance(link)
        fields["part"] = (part_names.get(name) or fields.get("key")
                          or name)
        fields["link"] = link_of.get(name)
        text = " ".join(f'{key}="{fields[key]}"'
                        for key in (*PART_FIELDS, "link") if fields.get(key))
        for block in link:
            if block.tag not in _GEOMETRY_BLOCKS or part_identity(block):
                continue
            block.insert(0, ET.Comment(f" sw2robot {text} "))


def unstamp_unfolded(root):
    """Remove the :func:`stamp_parts` stamps of every link that holds only
    its own part, so a link no fold touched is written as before.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The ``<robot>`` element, modified in place.
    """
    for link in root.findall("link"):
        blocks = [b for b in link if b.tag in _GEOMETRY_BLOCKS]
        parts = {part_identity(b).get("part") for b in blocks}
        own = provenance(link).get("key") or link.get("name")
        if parts - {own, None}:
            continue
        for block in blocks:
            for child in list(block):
                if part_identity_comment(child):
                    block.remove(child)


def part_identity_comment(node):
    """True for a stamp comment written by :func:`stamp_parts`.

    Parameters
    ----------
    node : xml.etree.ElementTree.Element

    Returns
    -------
    bool
    """
    import xml.etree.ElementTree as ET
    if node.tag is not ET.Comment:
        return False
    text = (node.text or "").strip()
    return text.startswith("sw2robot ") and "part" in dict(
        _PROVENANCE.findall(text))


def fold_keeping_parts(root, part_names=None, link_of=None, **merge_kwargs):
    """The fold of :func:`~.ros_export.fold_fixed_links` with each folded
    part's identity kept on the blocks it brings along (see
    :func:`stamp_parts`).

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The ``<robot>`` element, modified in place.
    part_names, link_of : dict or None
        Passed to :func:`stamp_parts`.
    **merge_kwargs
        Passed to :func:`~.ros_export.fold_fixed_links`.

    Returns
    -------
    int
        How many links were folded away.
    """
    from .ros_fold import fold_fixed_links
    stamp_parts(root, part_names, link_of)
    merged = fold_fixed_links(root, **merge_kwargs)
    unstamp_unfolded(root)
    return merged


def part_keys(block, link_key, folded):
    """The canonical keys a block's ``colors:`` / ``materials:`` entries are
    looked up by, most specific first.

    A block of a folded part answers to that part's key.  The link's own
    key also applies when the link is not itself one of its folded parts
    (a build variant's link, named after its sub-assembly): its entry then
    covers every part without an entry of its own.  A part of a link of
    several parts (stamped ``link=``, see :func:`stamp_parts`) answers to
    that link's key after its own.

    Parameters
    ----------
    block : xml.etree.ElementTree.Element
        A ``<visual>`` or ``<collision>`` element.
    link_key : str
        The canonical key of the link that holds it (its ``key=`` stamp,
        else its name: see :func:`sw2robot.exporter.linkref.link_key`).
    folded : set of str
        The parts stamped on that link's blocks.

    Returns
    -------
    list of str
    """
    identity = part_identity(block)
    part = identity.get("part", link_key)
    keys = [part]
    whole = identity.get("link")
    if whole and whole != part:
        keys.append(whole)
    elif part != link_key and link_key not in folded:
        keys.append(link_key)
    return keys


# ------------------------------------------------------------------ GLB write
def _vertices_of_one_colour(mesh):
    """``mesh``, with every vertex used by faces of one colour only.

    Returns ``mesh`` itself when that is so already; otherwise a copy in which
    each vertex between faces of different colours is there once per colour.
    Faces keep their order, shape and colour."""
    import numpy as np
    import trimesh

    colours = np.asarray(mesh.visual.face_colors)
    _, colour = np.unique(colours, axis=0, return_inverse=True)
    colour = np.repeat(np.asarray(colour).reshape(-1), 3)
    corners = np.asarray(mesh.faces).reshape(-1)
    pairs, inverse = np.unique(np.column_stack((corners, colour)), axis=0,
                               return_inverse=True)
    if len(pairs) == len(np.unique(corners)):
        return mesh
    out = trimesh.Trimesh(vertices=np.asarray(mesh.vertices)[pairs[:, 0]],
                          faces=np.asarray(inverse).reshape(-1, 3),
                          process=False)
    out.visual = trimesh.visual.ColorVisuals(mesh=out, face_colors=colours)
    out.units = mesh.units
    return out


def mesh_to_glb(mesh, path=None):
    """``mesh`` as a GLB that keeps its face colours exactly: its bytes, or
    written to the file ``path``.

    glTF has colours per vertex only, and trimesh gives a vertex the mean of
    its faces' colours, so a vertex between a red and a grey face would smear
    both.  Such a vertex is written once per colour
    (:func:`_vertices_of_one_colour`); any other mesh is written as it is."""
    if mesh.visual.kind == "face" and len(mesh.faces):
        mesh = _vertices_of_one_colour(mesh)
    return mesh.export(path, file_type="glb")


def restore_glb_face_colors(scene):
    """Turn the plain-colour materials of ``scene`` (a loaded GLB) into face
    colours, in place, when it has no image.

    A GLB with one material per colour, which :func:`glb_with_materials`
    writes, loads as one piece per material.  trimesh joins such pieces by
    packing their colours into one image, and the joined mesh then has one
    wrong colour (a grey) for every face; pieces with face colours are joined
    exactly.  A scene with an image is left whole: trimesh packs images and
    colours together, and turning only some of its pieces into face colours
    would change that.

    Parameters
    ----------
    scene : trimesh.Scene
        The loaded file.
    """
    import numpy as np
    import trimesh
    from trimesh.visual.color import to_rgba
    from trimesh.visual.material import PBRMaterial, SimpleMaterial

    found = []
    for mesh in scene.geometry.values():
        if not isinstance(mesh, trimesh.Trimesh) or mesh.visual.kind != "texture":
            continue
        material = mesh.visual.material
        if isinstance(material, PBRMaterial):
            if any(getattr(material, name, None) is not None for name in (
                    "baseColorTexture", "metallicRoughnessTexture",
                    "normalTexture", "occlusionTexture", "emissiveTexture")):
                return
            color = material.baseColorFactor
        elif isinstance(material, SimpleMaterial):
            if material.image is not None:
                return
            color = material.main_color
        else:
            return
        if color is not None:
            found.append((mesh, to_rgba(color)))
    for mesh, color in found:
        mesh.visual = trimesh.visual.ColorVisuals(
            mesh=mesh, face_colors=np.tile(color, (len(mesh.faces), 1)))


def _merge_by_image(textured):
    """``textured`` pieces (UVs + image) joined into one piece per distinct
    image, compared by its pixels; first-seen order kept.  New meshes: the
    inputs are not changed."""
    import hashlib

    import numpy as np
    import trimesh
    from trimesh.visual import TextureVisuals

    groups = {}
    for piece in textured:
        image = piece.visual.material.image
        key = (image.mode, image.size, hashlib.sha1(image.tobytes()).hexdigest())
        groups.setdefault(key, []).append(piece)
    out = []
    for pieces in groups.values():
        offsets = np.cumsum([0] + [len(p.vertices) for p in pieces[:-1]])
        merged = trimesh.Trimesh(
            vertices=np.vstack([p.vertices for p in pieces]),
            faces=np.vstack([p.faces + o for p, o in zip(pieces, offsets)]),
            process=False)
        merged.visual = TextureVisuals(uv=np.vstack([p.visual.uv for p in pieces]),
                                       image=pieces[0].visual.material.image)
        merged.units = pieces[0].units
        out.append(merged)
    return out


def glb_with_materials(mesh, metallic, roughness, name=None, textured=()):
    """GLB bytes of ``mesh`` split into one primitive per face colour, each
    bound to a glTF PBR material: ``baseColorFactor`` = that colour, plus the
    given ``metallic`` / ``roughness`` (and ``name``, so a consumer can dedupe).

    Why split rather than keep ``COLOR_0``: trimesh exports vertex colours and
    a material as alternatives (``ColorVisuals`` writes ``COLOR_0`` and no
    material; ``TextureVisuals`` writes the material and no colours) and its
    reader drops ``COLOR_0`` once a material is present, so scikit-robot's
    URDF->USD and any trimesh-based loader would see a white part.  Colours
    carried as ``baseColorFactor`` survive trimesh, the Omniverse asset
    converter (Isaac Sim) and three.js alike.  A one-colour part (the usual
    case) is a single primitive.

    ``textured`` -- trimesh pieces carrying ``TextureVisuals`` (UVs + image,
    see :func:`sw2robot.exporter.textures.split_textured`) -- are added as
    primitives of their own whose material has the image as
    ``baseColorTexture`` and the same metallic / roughness.  Pieces whose
    images have the same pixels share one primitive, so the image is written
    once (SolidWorks gives every face of a tiled appearance its own copy).
    ``mesh`` may then be None (every face textured).
    """
    import numpy as np
    import trimesh
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    scene = trimesh.Scene()
    for i, piece in enumerate(_merge_by_image(textured)):
        piece.visual = TextureVisuals(uv=piece.visual.uv, material=PBRMaterial(
            baseColorTexture=piece.visual.material.image,
            metallicFactor=float(metallic), roughnessFactor=float(roughness),
            name=f"{name}_texture_{i}" if name else f"texture_{i}"))
        label = f"{name or 'material'}_texture_{i}"
        scene.add_geometry(piece, node_name=label, geom_name=label)
    if mesh is None or len(mesh.faces) == 0:
        return scene.export(file_type="glb")
    if mesh.visual.kind in ("vertex", "face"):
        face_colors = np.asarray(mesh.visual.face_colors, dtype=np.uint8)
    else:
        face_colors = np.tile(np.array([191, 191, 191, 255], np.uint8),
                              (len(mesh.faces), 1))
    unique, inverse = np.unique(face_colors, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    for i, rgba in enumerate(unique):
        faces = np.nonzero(inverse == i)[0]
        part = (mesh.submesh([faces], append=True, repair=False)
                if len(unique) > 1 else mesh.copy())
        part.units = mesh.units
        # glTF draws a material OPAQUE unless told otherwise, whatever its
        # alpha: a see-through face (SolidWorks transparency) needs BLEND
        part.visual = TextureVisuals(material=PBRMaterial(
            baseColorFactor=[int(c) for c in rgba],
            metallicFactor=float(metallic), roughnessFactor=float(roughness),
            alphaMode="BLEND" if len(rgba) > 3 and rgba[3] < 255 else None,
            name=str(name) if name else None))
        label = f"{name or 'material'}_{i}"
        scene.add_geometry(part, node_name=label, geom_name=label)
    return scene.export(file_type="glb")


def glb_pbr(glb):
    """``(metallic, roughness, name)`` of the first material in ``glb``, or
    None when it has none -- the read-back for tests and verification."""
    import json
    import struct
    json_len, _t = struct.unpack_from("<II", glb, 12)
    tree = json.loads(glb[20:20 + json_len])
    mats = tree.get("materials") or []
    if not mats:
        return None
    p = mats[0].get("pbrMetallicRoughness") or {}
    return (p.get("metallicFactor"), p.get("roughnessFactor"), mats[0].get("name"))


def glb_materials(glb):
    """Every material of ``glb`` as ``(name, baseColorFactor, metallic, roughness)``."""
    import json
    import struct
    json_len, _t = struct.unpack_from("<II", glb, 12)
    tree = json.loads(glb[20:20 + json_len])
    out = []
    for m in tree.get("materials") or []:
        p = m.get("pbrMetallicRoughness") or {}
        out.append((m.get("name"), p.get("baseColorFactor"), p.get("metallicFactor"),
                    p.get("roughnessFactor")))
    return out
