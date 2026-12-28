"""A material on a mirrored copy wins over the target mass it takes from
its source link, in whichever order the two were set."""
import contextlib
import io

from test_variant_split_mirrored_link import _graph

from sw2robot.exporter.model import build_model

MIRROR = [{"root": "arm", "plane": "xz", "prefix": "mirrored_"}]


def _links(tmp_path, **extra):
    cfg = {"base": "base", "mirror_limbs": MIRROR, **extra}
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(_graph(), config=cfg, meshes_dir=str(tmp_path))
    return {c.link_name: c for c in model.components}


def test_copy_density_beats_source_target_mass(tmp_path):
    # the config holds no order: this is both orders of the editor's edits
    links = _links(tmp_path, masses={"arm": 0.025},
                   densities={"mirrored_arm": 7850})
    assert links["arm"].mass_target == 0.025
    copy = links["mirrored_arm"]
    assert copy.mass_target is None
    assert copy.density_override and copy.density == 7850


def test_masses_on_the_same_link_still_win(tmp_path):
    links = _links(tmp_path, masses={"arm": 0.025},
                   densities={"arm": 7850})
    assert links["arm"].mass_target == 0.025
    assert not links["arm"].density_override
