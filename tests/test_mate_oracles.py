"""The build's mate heuristics, checked against assemblies with a known answer.

``mate_graphs.generate(seed)`` assembles box parts into a tree whose saved
poses satisfy every mate (hinges, slides, bolted mounts; copies of one part
mated through different features).  For such an assembly physics says what
the URDF must be -- see ``mate_graphs.check_urdf``:

* zero joint values put every part where graph.json put it;
* at any joint values every mate still holds;
* a hinge turns about its CONCENTRIC axis, a slide moves along its rail, a
  bolted mount is fixed.

A failure prints the seed, every violation and the assembly.  Re-run one seed
with ``pytest tests/test_mate_oracles.py -k 'seed_17]'``.  The default run
tries ``N_FAST`` seeds; ``-m slow`` tries ``N_SLOW`` more.
"""
import pytest
from mate_graphs import build_and_check, generate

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
    violations = build_and_check(gen, str(tmp_path / "pkg"))
    capsys.readouterr()                     # the build's own log
    assert not violations, "\n".join(
        [f"{len(violations)} violation(s):", *violations, gen.describe()])


def _params(seeds):
    return [pytest.param(s, marks=pytest.mark.xfail(reason=KNOWN[s],
                                                    strict=True))
            if s in KNOWN else s for s in seeds]


@pytest.mark.parametrize("seed", _params(range(N_FAST)),
                         ids=lambda s: f"seed_{s}")
def test_generated_assembly_builds_its_physics(seed, tmp_path, capsys):
    _check(seed, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_FAST, N_FAST + N_SLOW)),
                         ids=lambda s: f"seed_{s}")
def test_generated_assembly_builds_its_physics_slow(seed, tmp_path, capsys):
    _check(seed, tmp_path, capsys)
