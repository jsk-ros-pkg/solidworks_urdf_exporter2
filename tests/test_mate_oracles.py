"""The build's mate heuristics, checked against assemblies with a known answer.

``mate_graphs.generate(seed)`` assembles box parts into a tree whose saved
poses satisfy every mate (hinges, slides, bolted mounts; copies of one part
mated through different features).  For such an assembly physics says what
the URDF must be -- see ``mate_graphs.check_urdf``:

* zero joint values put every part where graph.json put it;
* at any joint values every mate still holds;
* a hinge turns about its CONCENTRIC axis, a slide moves along its rail, a
  bolted mount is fixed.

Further oracles: every link's inertial is its box (``check_inertia``); the
ROS package's URDF, plain and folded, weighs the same at any joint values
(``check_export``); renumbering copies, moving part origins and redrawing
axis signs build the same joints (``kinematics_gap``); a four-bar
(``fourbar``) moves as one closed loop (``check_loop``).

A failure prints the seed, every violation and the assembly.  Re-run one seed
with ``pytest tests/test_mate_oracles.py -k 'seed_17]'``.  The default run
tries ``N_FAST`` seeds; ``-m slow`` tries ``N_SLOW`` more.
"""
import os

import numpy as np
import pytest
from mate_graphs import (build, check_export,
                         check_inertia, check_loop, check_poly_home,
                         check_urdf, flip_signs, fourbar, generate,
                         kinematics, kinematics_gap, relabel, reorigin)

N_FAST = 200
N_SLOW = 1000

# Seeds that fail on main through a known bug (strict xfail: a seed must
# start passing once every bug it hits is fixed, and then leaves this list).
# The unsolved-mate repair moves a copy pinned through another feature of its
# part onto the axis a sibling uses (#485).
SNAP_SEEDS = {
    18, 40, 41, 54, 58, 59, 78, 91, 99, 102, 113, 118, 119, 127, 154, 159,
    165, 166, 181, 193, 194, 210, 237, 242, 255, 278, 279, 314, 315, 349, 368,
    370, 416, 419, 436, 470, 480, 493, 517, 550, 566, 587, 589, 639, 659, 683,
    703, 715, 733, 737, 738, 740, 754, 763, 777, 818, 822, 842, 886, 889, 908,
    918, 932, 950, 953, 958, 960, 974, 975, 1002, 1004, 1057, 1069, 1083,
    1105, 1132, 1160, 1163, 1195,
}
# A copy that its own mates bolt down takes the hinge or slide of a copy
# of the same part elsewhere (the mirror-copy joint fallback).
MIRROR_SEEDS = {
    0, 5, 7, 9, 15, 18, 19, 20, 22, 24, 32, 43, 44, 53, 58, 70, 72, 73, 78,
    85, 87, 96, 103, 106, 116, 119, 124, 127, 129, 131, 134, 136, 139, 144,
    149, 153, 154, 156, 159, 161, 166, 167, 168, 170, 175, 178, 179, 188, 189,
    194, 196, 197, 198, 205, 218, 222, 226, 237, 240, 242, 243, 244, 249, 252,
    253, 255, 257, 262, 263, 266, 269, 275, 278, 287, 289, 295, 303, 305, 307,
    308, 313, 314, 320, 323, 346, 349, 354, 359, 361, 367, 371, 387, 390, 392,
    396, 399, 403, 407, 408, 411, 414, 418, 424, 425, 432, 436, 437, 444, 452,
    455, 457, 461, 465, 470, 476, 486, 489, 491, 492, 501, 502, 504, 507, 511,
    514, 522, 527, 532, 534, 543, 553, 556, 560, 568, 571, 573, 575, 590, 592,
    593, 594, 597, 599, 604, 606, 608, 609, 610, 611, 614, 617, 620, 622, 626,
    629, 632, 636, 638, 640, 649, 652, 653, 655, 665, 666, 671, 679, 687, 691,
    698, 703, 704, 709, 710, 714, 715, 730, 731, 736, 737, 752, 754, 761, 763,
    764, 769, 779, 781, 785, 787, 789, 794, 795, 797, 802, 803, 804, 808, 812,
    814, 815, 818, 821, 822, 839, 841, 847, 860, 861, 866, 867, 870, 874, 879,
    884, 887, 893, 894, 895, 901, 902, 905, 915, 918, 919, 922, 924, 926, 932,
    934, 940, 941, 943, 948, 949, 951, 952, 954, 964, 967, 970, 975, 976, 977,
    979, 991, 993, 995, 997, 999, 1000, 1012, 1017, 1018, 1021, 1022, 1025,
    1026, 1031, 1040, 1045, 1052, 1054, 1057, 1058, 1059, 1064, 1065, 1072,
    1078, 1083, 1085, 1086, 1089, 1092, 1098, 1104, 1105, 1113, 1119, 1128,
    1137, 1141, 1143, 1149, 1150, 1158, 1159, 1160, 1162, 1178, 1182, 1185,
    1186, 1188, 1195, 1196,
}
KNOWN = {s: " + ".join(
    name for name, seeds in (("#485 unsolved-mate snap", SNAP_SEEDS),
                             ("mirror fallback on a rigid copy", MIRROR_SEEDS))
    if s in seeds) for s in SNAP_SEEDS | MIRROR_SEEDS}


def _check(seed, tmp_path, capsys):
    gen = generate(seed)
    urdf = build(gen, str(tmp_path / "pkg"))
    violations = check_urdf(gen, urdf) + check_inertia(gen, urdf)
    capsys.readouterr()                     # the build's own log
    assert not violations, "\n".join(
        [f"{len(violations)} violation(s):", *violations, gen.describe()])


def _params(seeds, known=KNOWN):
    return [pytest.param(s, marks=pytest.mark.xfail(reason=known[s],
                                                    strict=True))
            if s in known else s for s in seeds]


def _known(table):
    """``{reason: seeds}`` -> ``{seed: reasons}``."""
    out = {}
    for reason, seeds in table.items():
        for s in seeds:
            out[s] = f"{out[s]} + {reason}" if s in out else reason
    return out


@pytest.mark.parametrize("seed", _params(range(N_FAST)),
                         ids=lambda s: f"seed_{s}")
def test_generated_assembly_builds_its_physics(seed, tmp_path, capsys):
    _check(seed, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_FAST, N_FAST + N_SLOW)),
                         ids=lambda s: f"seed_{s}")
def test_generated_assembly_builds_its_physics_slow(seed, tmp_path, capsys):
    _check(seed, tmp_path, capsys)


# ------------------------------------------------- the same robot, redrawn
# Renumbering the copies of a part, taking a part file's origin and axes
# elsewhere (mesh, features and saved poses moving with them), and drawing
# each cylinder axis's reported sign again describe the same mechanism: the
# built joints (world axis, hinge line, limits, parent) must not change.
# The ROS package's URDF, plain and with fixed links folded, must weigh what
# the parts weigh at any joint values.
N_META = 100
N_META_SLOW = 400
# a redrawn assembly runs into the two known bugs on further seeds
META_SNAP_SEEDS = {
    18, 28, 103, 115, 127, 178, 181, 230, 278, 370, 371, 399, 416, 439, 480,
    481,
}
META_MIRROR_SEEDS = {
    0, 5, 7, 9, 15, 18, 19, 20, 22, 24, 32, 43, 44, 53, 58, 70, 72, 73, 78, 85,
    87, 96, 103, 106, 116, 119, 124, 127, 129, 131, 134, 136, 139, 144, 149,
    153, 154, 156, 159, 161, 166, 167, 168, 170, 175, 178, 179, 188, 189, 194,
    196, 197, 198, 205, 218, 222, 226, 237, 240, 242, 243, 244, 249, 252, 253,
    255, 257, 262, 263, 266, 269, 275, 278, 287, 289, 295, 303, 305, 307, 308,
    313, 314, 320, 323, 346, 349, 354, 359, 361, 367, 371, 387, 390, 392, 396,
    399, 403, 407, 408, 411, 414, 418, 424, 425, 432, 436, 437, 444, 452, 455,
    457, 461, 465, 470, 476, 486, 489, 491, 492,
}
META_KNOWN = _known({"#485 unsolved-mate snap": META_SNAP_SEEDS,
                     "mirror fallback on a rigid copy": META_MIRROR_SEEDS})


def _check_meta(seed, tmp_path, capsys):
    gen = generate(seed)
    pkg = str(tmp_path / "pkg")
    urdf = build(gen, pkg)
    out = check_export(gen, pkg, urdf, False) + check_export(gen, pkg, urdf,
                                                            True)
    rng = np.random.default_rng(seed + 7)
    moved, rename = relabel(gen, rng)
    variants = [("relabel", moved, rename), ("reorigin", reorigin(gen, rng),
                                              None),
                ("flip signs", flip_signs(gen, rng), None)]
    for tag, other, names in variants:
        o = build(other, str(tmp_path / tag.replace(" ", "_")))
        out += [f"{tag}: {x}" for x in kinematics_gap(
            kinematics(gen, urdf), kinematics(other, o), names)]
        if tag == "reorigin":
            out += [f"{tag}: {x}" for x in check_urdf(other, o)
                    + check_inertia(other, o)]
    capsys.readouterr()
    assert not out, "\n".join([f"{len(out)} violation(s):", *out,
                               gen.describe()])


@pytest.mark.parametrize("seed", _params(range(N_META), META_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_redrawn_assembly_builds_the_same_robot(seed, tmp_path, capsys):
    _check_meta(seed, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_META, N_META + N_META_SLOW),
                                         META_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_redrawn_assembly_builds_the_same_robot_slow(seed, tmp_path, capsys):
    _check_meta(seed, tmp_path, capsys)


# ------------------------------------------------------- closed four-bars
# ``fourbar(seed, parallelogram)``: one degree of freedom, a loop that must
# stay shut at every driver value inside the limits -- exactly through the
# URDF's linear <mimic> for a parallelogram, to LOOP_TOL through the
# joints.yaml ``poly`` for a general four-bar -- and a coupling that does not
# depend on the reported sign of any hinge axis.
N_LOOP = 50
N_LOOP_SLOW = 250
# The coupling is fit to a solution that jumps to the crossed assembly where
# a parallelogram passes its change point (or by 2 pi where a member's angle
# crosses +-pi); its limits then also depend on the reported axis signs.
LOOP_BRANCH_PAR = {
    0, 2, 3, 4, 5, 13, 14, 16, 19, 22, 24, 25, 26, 28, 29, 31, 32, 33, 34, 35,
    36, 37, 40, 42, 44, 45, 49, 50, 51, 52, 54, 55, 56, 60, 62, 64, 65, 66, 67,
    69, 72, 74, 75, 81, 83, 84, 85, 87, 88, 90, 92, 93, 96, 98, 99, 101, 102,
    103, 104, 106, 107, 108, 111, 113, 115, 116, 117, 121, 122, 123, 124, 125,
    127, 128, 130, 131, 133, 134, 136, 137, 138, 139, 140, 141, 143, 147, 154,
    157, 158, 159, 160, 163, 164, 166, 168, 170, 172, 173, 174, 176, 177, 178,
    180, 181, 183, 184, 186, 187, 188, 189, 190, 191, 192, 193, 195, 197, 199,
    200, 201, 202, 204, 206, 207, 209, 210, 213, 215, 216, 218, 219, 220, 221,
    222, 223, 224, 225, 229, 233, 235, 237, 239, 243, 245, 248, 249, 251, 255,
    259, 260, 262, 263, 266, 271, 274, 276, 277, 280, 281, 282, 283, 284, 287,
    288, 293, 294, 295, 296, 299,
}
LOOP_BRANCH_GEN = {
    0, 2, 4, 8, 9, 16, 19, 22, 23, 27, 28, 33, 34, 39, 51, 53, 55, 57, 61, 62,
    64, 72, 73, 74, 82, 84, 85, 90, 91, 94, 97, 100, 102, 103, 106, 111, 114,
    116, 122, 123, 126, 127, 134, 137, 138, 140, 142, 145, 147, 149, 154, 155,
    160, 161, 162, 164, 165, 166, 177, 178, 183, 186, 188, 192, 204, 205, 207,
    209, 213, 225, 226, 229, 237, 239, 240, 244, 247, 248, 250, 254, 261, 263,
    264, 268, 270, 273, 275, 281, 283, 284, 286, 289, 290, 294, 295, 296,
}
# A general four-bar's cubic poly does not pass through the saved pose and
# leaves the loop open by more than LOOP_TOL.
LOOP_POLY_GEN = {
    0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 21, 22, 23,
    25, 26, 27, 28, 29, 30, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 45, 46,
    47, 48, 49, 50, 51, 53, 54, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68,
    70, 71, 72, 73, 74, 75, 76, 77, 78, 81, 82, 83, 84, 85, 86, 87, 90, 91, 92,
    93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108,
    110, 113, 114, 115, 116, 118, 119, 120, 121, 122, 123, 126, 127, 128, 129,
    130, 131, 133, 134, 135, 136, 137, 138, 140, 142, 145, 146, 147, 148, 149,
    151, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 164, 165, 166, 167,
    168, 169, 170, 171, 172, 174, 176, 177, 178, 179, 181, 182, 185, 186, 187,
    188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 203,
    204, 205, 206, 207, 209, 210, 211, 212, 213, 214, 215, 216, 217, 219, 220,
    221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 233, 235, 236, 237,
    238, 240, 241, 242, 243, 244, 247, 248, 249, 250, 251, 252, 253, 254, 255,
    256, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 270, 271, 272,
    273, 274, 275, 276, 277, 278, 279, 280, 281, 283, 284, 285, 286, 288, 289,
    290, 291, 293, 294, 295, 296, 297, 298, 299,
}
# Saved near one toggle, the loop gets no coupling at all (the reachable
# arc is taken symmetric, so the near toggle makes it empty).
LOOP_TOGGLE_GEN = {
    6, 17, 20, 24, 31, 42, 52, 55, 69, 75, 79, 83, 88, 89, 109, 124, 125, 132,
    139, 141, 143, 144, 150, 161, 163, 173, 182, 183, 202, 239, 247, 250, 254,
    257, 269, 287,
}
# The same jumps make the result follow set order, so these seeds pass or
# fail with PYTHONHASHSEED (seen over hash seeds 0..11); not strict.
LOOP_HASH_PAR = {
    6, 9, 10, 12, 27, 30, 39, 46, 47, 48, 57, 76, 79, 80, 89, 97, 100, 105,
    109, 114, 129, 135, 150, 155, 156, 165, 175, 185, 198, 205, 208, 212, 214,
    217, 226, 227, 228, 234, 236, 246, 247, 250, 253, 256, 257, 264, 265, 267,
    268, 269, 270, 275, 286, 292, 298,
}
LOOP_HASH_GEN = {
    43, 56, 80, 112, 117, 156, 175, 180, 184, 208, 218, 232, 234, 245, 246,
    282, 292,
}
LOOP_KNOWN = {
    True: _known({"four-bar fit across a change point": LOOP_BRANCH_PAR}),
    False: _known({"four-bar fit across a jump in its solution":
                   LOOP_BRANCH_GEN,
                   "four-bar poly off the loop": LOOP_POLY_GEN,
                   "four-bar near a toggle left uncoupled":
                   LOOP_TOGGLE_GEN}),
}
LOOP_HASH = {True: LOOP_HASH_PAR, False: LOOP_HASH_GEN}


def _check_loop(seed, parallelogram, tmp_path, capsys):
    gen = fourbar(seed, parallelogram=parallelogram)
    pkg = str(tmp_path / "pkg")
    urdf = build(gen, pkg)
    out = check_urdf(gen, urdf, n_samples=0) + check_inertia(gen, urdf)
    other = flip_signs(gen, np.random.default_rng(seed + 3))
    o = build(other, str(tmp_path / "flip"))
    out += [f"flip signs: {x}" for x in kinematics_gap(
        kinematics(gen, urdf), kinematics(other, o))]
    urdf.load_polys(os.path.join(pkg, f"{gen.graph.robot_name}.joints.yaml"))
    out += check_loop(gen, urdf) + check_poly_home(urdf)
    capsys.readouterr()
    assert not out, "\n".join([f"{len(out)} violation(s):", *out,
                               gen.describe()])


@pytest.mark.parametrize("parallelogram", [True, False],
                         ids=["parallelogram", "general"])
@pytest.mark.parametrize("seed", range(N_LOOP), ids=lambda s: f"seed_{s}")
def test_four_bar_moves_as_one_loop(seed, parallelogram, tmp_path, capsys,
                                    request):
    _xfail_loop(request, seed, parallelogram)
    _check_loop(seed, parallelogram, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("parallelogram", [True, False],
                         ids=["parallelogram", "general"])
@pytest.mark.parametrize("seed", range(N_LOOP, N_LOOP + N_LOOP_SLOW),
                         ids=lambda s: f"seed_{s}")
def test_four_bar_moves_as_one_loop_slow(seed, parallelogram, tmp_path,
                                         capsys, request):
    _xfail_loop(request, seed, parallelogram)
    _check_loop(seed, parallelogram, tmp_path, capsys)


def _xfail_loop(request, seed, parallelogram):
    reason = LOOP_KNOWN[parallelogram].get(seed)
    if reason:
        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=True))
    elif seed in LOOP_HASH[parallelogram]:
        request.node.add_marker(pytest.mark.xfail(
            reason="four-bar coupling follows set order (PYTHONHASHSEED)",
            strict=False))
