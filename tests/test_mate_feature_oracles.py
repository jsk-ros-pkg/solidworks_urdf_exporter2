"""The build's special mate kinds and graph features, against known answers.

Each generator in ``mate_features`` makes an assembly whose saved pose
satisfies every mate and whose motion physics fixes; on top of the tree
oracles of ``mate_graphs.check_urdf`` (zero pose, joint kinds and axes,
mates at any joint values) and ``check_inertia``, each adds the property of
its feature:

* ``rack_pinion``: two racks on one pinion move equal and opposite;
* ``gears``: a gear train's GEAR mates leave every gear on its own pin;
* ``limited``: a LimitDistance / LimitAngle pair moves ``a`` against ``b``
  by ``q`` along / about the mate's axis over exactly its range;
* ``contact_hinges``: a hinge whose axis is reported far away gets its
  joint frame on the plane where its parts meet;
* ``declared``: a joint stated in graph.json moves its child as stated;
* ``generate`` again from the joints.yaml its build wrote: the same joints;
* ``hidden_parts``: hiding parts held rigidly to the base changes nothing
  about how the visible parts move, and the hidden ones show and weigh
  nothing;
* ``wrapped``: a moving branch made a sub-assembly builds the flat robot.

A failure prints the seed, every violation and the assembly.  The default
run tries ``N_FAST`` seeds per generator; ``-m slow`` tries ``N_SLOW`` more.
"""
import pytest
from mate_features import (
    check_contact,
    check_declared,
    check_limits,
    check_racks,
    check_roundtrip,
    check_wrapped,
    contact_hinges,
    declared,
    gears,
    hidden_parts,
    limited,
    rack_pinion,
    wrapped,
)
from mate_graphs import build, check_inertia, check_urdf, generate

# a check over generated inputs: the Linux pytest job runs it; the macOS
# and Windows jobs leave it out to stay within their time limits
pytestmark = pytest.mark.generated

N_FAST = 40
N_SLOW = 260


def _run(gen, extra, tmp_path, capsys):
    pkg = str(tmp_path / "pkg")
    urdf = build(gen, pkg)
    hidden = getattr(gen, "hidden", ())
    out = check_urdf(gen, urdf, hidden=hidden) \
        + check_inertia(gen, urdf, hidden=hidden) + extra(gen, urdf, pkg)
    capsys.readouterr()
    assert not out, "\n".join([f"{len(out)} violation(s):", *out,
                               gen.describe()])


def _with(check):
    """An oracle of ``(gen, urdf)`` as an extra check for :func:`_run`."""
    return lambda gen, urdf, pkg: check(gen, urdf)


def _roundtrip(gen, urdf, pkg):
    return check_roundtrip(gen, pkg, urdf)


# ------------------------------------------------------ rack and pinion
@pytest.mark.parametrize("seed", range(N_FAST),
                         ids=lambda s: f"seed_{s}")
def test_racks_on_one_pinion_move_opposite(seed, tmp_path, capsys):
    _run(rack_pinion(seed), _with(check_racks), tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(N_FAST, N_FAST + N_SLOW),
                         ids=lambda s: f"seed_{s}")
def test_racks_on_one_pinion_move_opposite_slow(seed, tmp_path, capsys):
    _run(rack_pinion(seed), _with(check_racks), tmp_path, capsys)


# ------------------------------------------------------------ gear trains
def _nothing(gen, urdf, pkg):
    return []


@pytest.mark.parametrize("seed", range(N_FAST), ids=lambda s: f"seed_{s}")
def test_gear_mates_leave_each_gear_on_its_pin(seed, tmp_path, capsys):
    _run(gears(seed), _nothing, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(N_FAST, N_FAST + N_SLOW),
                         ids=lambda s: f"seed_{s}")
def test_gear_mates_leave_each_gear_on_its_pin_slow(seed, tmp_path, capsys):
    _run(gears(seed), _nothing, tmp_path, capsys)


# ------------------------------------------------------------ limit mates
@pytest.mark.parametrize("seed", range(N_FAST),
                         ids=lambda s: f"seed_{s}")
def test_limit_mates_move_their_pair_over_their_range(seed, tmp_path, capsys):
    _run(limited(seed), _with(check_limits), tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(N_FAST, N_FAST + N_SLOW),
                         ids=lambda s: f"seed_{s}")
def test_limit_mates_move_their_pair_over_their_range_slow(seed, tmp_path,
                                                           capsys):
    _run(limited(seed), _with(check_limits), tmp_path, capsys)


# --------------------------------------------------------- contact planes
@pytest.mark.parametrize("seed", range(N_FAST),
                         ids=lambda s: f"seed_{s}")
def test_hinge_frame_sits_where_its_parts_meet(seed, tmp_path, capsys):
    _run(contact_hinges(seed), _with(check_contact), tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(N_FAST, N_FAST + N_SLOW),
                         ids=lambda s: f"seed_{s}")
def test_hinge_frame_sits_where_its_parts_meet_slow(seed, tmp_path, capsys):
    _run(contact_hinges(seed), _with(check_contact), tmp_path, capsys)


# ------------------------------------------------------ declared joints
# GraphState.joints: type, range, and the child moving along / about the
# declared axis, whichever way round the tree holds the pair.
@pytest.mark.parametrize("seed", range(N_FAST),
                         ids=lambda s: f"seed_{s}")
def test_declared_joints_move_as_declared(seed, tmp_path, capsys):
    _run(declared(seed), _with(check_declared), tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(N_FAST, N_FAST + N_SLOW),
                         ids=lambda s: f"seed_{s}")
def test_declared_joints_move_as_declared_slow(seed, tmp_path, capsys):
    _run(declared(seed), _with(check_declared), tmp_path, capsys)


# ----------------------------------------------- joints.yaml round trip
# Building again from the joints.yaml a build wrote gives the same joints.
@pytest.mark.parametrize("seed", range(N_FAST),
                         ids=lambda s: f"seed_{s}")
def test_build_again_from_its_joints_yaml(seed, tmp_path, capsys):
    _run(generate(seed), _roundtrip, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(N_FAST, N_FAST + N_SLOW),
                         ids=lambda s: f"seed_{s}")
def test_build_again_from_its_joints_yaml_slow(seed, tmp_path, capsys):
    _run(generate(seed), _roundtrip, tmp_path, capsys)


# ----------------------------------------------------------- hidden parts
@pytest.mark.parametrize("seed", range(N_FAST),
                         ids=lambda s: f"seed_{s}")
def test_hiding_a_rigid_part_keeps_the_motion(seed, tmp_path, capsys):
    _run(hidden_parts(seed), _nothing, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(N_FAST, N_FAST + N_SLOW),
                         ids=lambda s: f"seed_{s}")
def test_hiding_a_rigid_part_keeps_the_motion_slow(seed, tmp_path, capsys):
    _run(hidden_parts(seed), _nothing, tmp_path, capsys)


# --------------------------------------------------------- sub-assemblies
def _wrap_seeds(seeds):
    # seeds whose tree has a branch that moves inside (most of them)
    return [s for s in seeds if wrapped(s)[1] is not None]


def _check_wrapped(seed, tmp_path, capsys):
    flat, gen = wrapped(seed)
    out = check_wrapped(flat, gen, str(tmp_path / "pkg"))
    capsys.readouterr()
    assert not out, "\n".join([f"{len(out)} violation(s):", *out,
                               f"wrapped: {sorted(gen.inside)}",
                               flat.describe()])


@pytest.mark.parametrize("seed", _wrap_seeds(range(N_FAST)),
                         ids=lambda s: f"seed_{s}")
def test_a_sub_assembly_builds_the_flat_robot(seed, tmp_path, capsys):
    _check_wrapped(seed, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _wrap_seeds(range(N_FAST, N_FAST + N_SLOW)),
                         ids=lambda s: f"seed_{s}")
def test_a_sub_assembly_builds_the_flat_robot_slow(seed, tmp_path, capsys):
    _check_wrapped(seed, tmp_path, capsys)
