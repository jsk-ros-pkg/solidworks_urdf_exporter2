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

N_FAST = 40
N_SLOW = 260


def _known(table):
    out = {}
    for reason, seeds in table.items():
        for s in seeds:
            out[s] = f"{out[s]} + {reason}" if s in out else reason
    return out


def _params(seeds, known):
    return [pytest.param(s, marks=pytest.mark.xfail(reason=known[s],
                                                    strict=True))
            if s in known else s for s in seeds]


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
# A rack bolted to a carriage, with a copy of the rack sliding elsewhere,
# takes its twin's slide (the mirror-copy joint fallback).
RACK_MIRROR = set()          # none left: fixed
RACK_KNOWN = _known({"mirror fallback on a rigid copy": RACK_MIRROR})


@pytest.mark.parametrize("seed", _params(range(N_FAST), RACK_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_racks_on_one_pinion_move_opposite(seed, tmp_path, capsys):
    _run(rack_pinion(seed), _with(check_racks), tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_FAST, N_FAST + N_SLOW),
                                         RACK_KNOWN),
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
# Seeds the two known tree bugs (#485 snap, mirror fallback on a rigid copy)
# reach; found by running each with only the other bug fixed.
LIMIT_SNAP = set()          # none left: fixed
LIMIT_MIRROR = set()          # none left: fixed
LIMIT_KNOWN = _known({"#485 unsolved-mate snap": LIMIT_SNAP,
                      "mirror fallback on a rigid copy": LIMIT_MIRROR})


@pytest.mark.parametrize("seed", _params(range(N_FAST), LIMIT_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_limit_mates_move_their_pair_over_their_range(seed, tmp_path, capsys):
    _run(limited(seed), _with(check_limits), tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_FAST, N_FAST + N_SLOW),
                                         LIMIT_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_limit_mates_move_their_pair_over_their_range_slow(seed, tmp_path,
                                                           capsys):
    _run(limited(seed), _with(check_limits), tmp_path, capsys)


# --------------------------------------------------------- contact planes
CONTACT_SNAP = set()          # none left: fixed
CONTACT_MIRROR = set()          # none left: fixed
CONTACT_KNOWN = _known({"#485 unsolved-mate snap": CONTACT_SNAP,
                        "mirror fallback on a rigid copy": CONTACT_MIRROR})


@pytest.mark.parametrize("seed", _params(range(N_FAST), CONTACT_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_hinge_frame_sits_where_its_parts_meet(seed, tmp_path, capsys):
    _run(contact_hinges(seed), _with(check_contact), tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_FAST, N_FAST + N_SLOW),
                                         CONTACT_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_hinge_frame_sits_where_its_parts_meet_slow(seed, tmp_path, capsys):
    _run(contact_hinges(seed), _with(check_contact), tmp_path, capsys)


# ------------------------------------------------------ declared joints
# GraphState.joints: type, range, and the child moving along / about the
# declared axis, whichever way round the tree holds the pair.
DECLARED_SNAP = set()          # none left: fixed
DECLARED_MIRROR = set()          # none left: fixed
DECLARED_KNOWN = _known({"#485 unsolved-mate snap": DECLARED_SNAP,
                         "mirror fallback on a rigid copy": DECLARED_MIRROR})


@pytest.mark.parametrize("seed", _params(range(N_FAST), DECLARED_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_declared_joints_move_as_declared(seed, tmp_path, capsys):
    _run(declared(seed), _with(check_declared), tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_FAST, N_FAST + N_SLOW),
                                         DECLARED_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_declared_joints_move_as_declared_slow(seed, tmp_path, capsys):
    _run(declared(seed), _with(check_declared), tmp_path, capsys)


# ----------------------------------------------- joints.yaml round trip
# Building again from the joints.yaml a build wrote gives the same joints.
ROUNDTRIP_SNAP = set()          # none left: fixed
ROUNDTRIP_MIRROR = set()          # none left: fixed
ROUNDTRIP_KNOWN = _known({"#485 unsolved-mate snap": ROUNDTRIP_SNAP,
                          "mirror fallback on a rigid copy": ROUNDTRIP_MIRROR})


@pytest.mark.parametrize("seed", _params(range(N_FAST), ROUNDTRIP_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_build_again_from_its_joints_yaml(seed, tmp_path, capsys):
    _run(generate(seed), _roundtrip, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_FAST, N_FAST + N_SLOW),
                                         ROUNDTRIP_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_build_again_from_its_joints_yaml_slow(seed, tmp_path, capsys):
    _run(generate(seed), _roundtrip, tmp_path, capsys)


# ----------------------------------------------------------- hidden parts
# Leave-one-out: the seeds each bug breaks once every other fix is in.
HIDDEN_SNAP = set()          # none left: fixed
HIDDEN_MIRROR = set()          # none left: fixed
# A visible part held only through a hidden part loses its joint: the
# support walk stops at a part hanging on the hidden one, a moving mate to a
# dependent part counts as holding, a rigid mount is never kept.
HIDDEN_SUPPORT = set()          # none left: fixed
HIDDEN_KNOWN = _known({"#485 unsolved-mate snap": HIDDEN_SNAP,
                       "mirror fallback on a rigid copy": HIDDEN_MIRROR,
                       "hidden part dropped under a part it holds":
                       HIDDEN_SUPPORT})


@pytest.mark.parametrize("seed", _params(range(N_FAST), HIDDEN_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_hiding_a_rigid_part_keeps_the_motion(seed, tmp_path, capsys):
    _run(hidden_parts(seed), _nothing, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_FAST, N_FAST + N_SLOW),
                                         HIDDEN_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_hiding_a_rigid_part_keeps_the_motion_slow(seed, tmp_path, capsys):
    _run(hidden_parts(seed), _nothing, tmp_path, capsys)


# --------------------------------------------------------- sub-assemblies
WRAP_SNAP = set()          # none left: fixed
WRAP_MIRROR = set()          # none left: fixed
WRAP_KNOWN = _known({"#485 unsolved-mate snap": WRAP_SNAP,
                     "mirror fallback on a rigid copy": WRAP_MIRROR})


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


@pytest.mark.parametrize("seed", _params(_wrap_seeds(range(N_FAST)),
                                         WRAP_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_a_sub_assembly_builds_the_flat_robot(seed, tmp_path, capsys):
    _check_wrapped(seed, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(
    _wrap_seeds(range(N_FAST, N_FAST + N_SLOW)), WRAP_KNOWN),
    ids=lambda s: f"seed_{s}")
def test_a_sub_assembly_builds_the_flat_robot_slow(seed, tmp_path, capsys):
    _check_wrapped(seed, tmp_path, capsys)
