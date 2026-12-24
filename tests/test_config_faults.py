"""joints.yaml with one bad setting among valid feature combinations.

``tests/configgen.py`` builds a valid combination of features from a seed
(see ``tests/test_config_combinations.py``); one setting is then made
wrong -- a reference to a link, joint, part, frame or variant that does not
exist, or a value of the wrong kind.  Whatever the combination, the build
must do one of two things (the rule ``jointcfg.ConfigError`` /
``variant.VariantError`` / ``collision.CollisionConfigError`` follow: each
is a ``ValueError`` naming what is wrong):

* stop with a ``ValueError`` whose message names the bad value (or key:
  a top-level key no reader knows -- a typo, a row key out of its row --
  is a fault too), or that follows a ``WARN`` line naming it (the build
  went on past the bad value and stopped on what it led to), or
* finish, print a line naming the bad value (the build's ``WARN:`` lines,
  e.g. a port whose parent matches no link, model.resolve_ports), and
  write a URDF that urdfdom's ``check_urdf`` accepts.

A ``link_names:`` / ``joint_names:`` key that names nothing is not a
fault: "fixed joints the build adds for unlisted parts, and keys an older
editor wrote, have one legitimately" (jointcfg.validate docstring).

A crash with any other exception (``KeyError``, ``TypeError``,
``AttributeError`` ...) or a build that says nothing about the bad value is
a failure.  A failure prints the example, the seed, the fault, the smallest
set of features it still fails with, and the joints.yaml.

The first ``CI_SEEDS`` seeds run by default; the rest carry the ``slow``
mark.
"""

import copy
import shutil
import subprocess

import configgen as G
import numpy as np
import pytest
from test_config_combinations import built_example

# a check over generated inputs: the Linux pytest job runs it; the macOS
# and Windows jobs leave it out to stay within their time limits
pytestmark = pytest.mark.generated

CI_SEEDS = 3
SLOW_SEEDS = 200
SEEDS = ([pytest.param(s, id=f"seed{s}") for s in range(CI_SEEDS)]
         + [pytest.param(s, id=f"seed{s}", marks=pytest.mark.slow)
            for s in range(CI_SEEDS, CI_SEEDS + SLOW_SEEDS)])
CHECK_URDF = shutil.which("check_urdf")
BAD = "zz_no_such_thing"


@pytest.fixture(scope="module", params=G.EXAMPLES, ids=lambda p: p.name)
def example(request, tmp_path_factory):
    """One checked-in example, built (test_config_combinations); the faults
    pick joint rows, which a part folded into another link also has."""
    return built_example(request.param, tmp_path_factory)


def _rows(cfg):
    return [r for r in cfg.get("joints") or [] if isinstance(r, dict)]


def _movable_rows(cfg):
    return [r for r in _rows(cfg) if r.get("type") in G.MOVABLE]


# Each fault: (name, apply(cfg, rng) -> the token the build must name -- or
# a tuple of tokens, any one of which will do -- or None when the config has
# nothing to break that way).
def _mimic_master(cfg, rng):
    rows = _movable_rows(cfg)
    if not rows:
        return None
    row = rows[int(rng.integers(len(rows)))]
    row["mimic"] = {"joint": BAD, "multiplier": 1.0, "offset": 0.0}
    return BAD


def _mirror_root(cfg, rng):
    cfg.setdefault("mirror_limbs", []).append({"root": BAD,
                                               "prefix": "zz_"})
    return BAD


def _per_link(section):
    def apply(cfg, rng):
        if section == "frame_only":
            cfg.setdefault("frame_only", []).append(BAD)
        else:
            cfg.setdefault(section, {})[BAD] = 0.5 if section == "masses" \
                else 1000.0
        return BAD
    return apply


def _sensor_link(cfg, rng):
    cfg.setdefault("gazebo_sensors", []).append(
        {"name": "zz_sensor", "type": str(rng.choice(["imu", "contact"])),
         "link": BAD})
    return BAD


def _contact_without_collision(cfg, rng):
    """A contact sensor on a link ``frame_only:`` leaves without collision:
    there is nothing for it to report (skrobot's ROS 2 sensor export refuses
    it, and so does a variant build)."""
    # a link with a `collision:` entry is refused as frame_only on its own;
    # one that already carries a contact sensor would stop on that sensor
    names = cfg.get("link_names") or {}
    kept = {str(k) for k in (cfg.get("collision") or {})}
    kept |= {str(s.get("link")) for s in cfg.get("gazebo_sensors") or []
             if isinstance(s, dict) and s.get("type") == "contact"}
    rows = [r for r in _rows(cfg) if str(r.get("child")) != str(cfg.get("base"))
            and str(r.get("child")) not in kept
            and str(names.get(str(r.get("child")))) not in kept]
    if not rows:
        return None
    link = str(rows[int(rng.integers(len(rows)))]["child"])
    cfg.setdefault("frame_only", []).append(link)
    cfg.setdefault("gazebo_sensors", []).append(
        {"name": "zz_contact", "type": "contact", "link": link})
    return ("zz_contact",)


def _port_parent(cfg, rng):
    cfg.setdefault("ports", []).append({"parent": BAD, "xyz": [0, 0, 0.01]})
    return BAD


def _row_child(cfg, rng):
    rows = _rows(cfg)
    if not rows:
        return None
    rows[int(rng.integers(len(rows)))]["child"] = BAD
    return BAD


def _row_parent(cfg, rng):
    rows = _rows(cfg)
    if not rows:
        return None
    rows[int(rng.integers(len(rows)))]["parent"] = BAD
    return BAD


def _base(cfg, rng):
    cfg["base"] = BAD
    return BAD


def _row_type(cfg, rng):
    rows = _rows(cfg)
    if not rows:
        return None
    rows[int(rng.integers(len(rows)))]["type"] = "zz_hinge"
    return "zz_hinge"


def _up_axis(cfg, rng):
    cfg["up_axis"] = "zz_up"
    return "zz_up"


def _world_link(cfg, rng):
    cfg["world_link"] = BAD
    return BAD


def _mimic_of_fixed(cfg, rng):
    """A mimic naming a joint that exists but does not move."""
    rows = _movable_rows(cfg)
    fixed = [r for r in _rows(cfg) if r.get("type") == "fixed"]
    if not rows or not fixed:
        return None
    f = fixed[int(rng.integers(len(fixed)))]
    jid = f"{f['parent']}__{f['child']}"
    row = rows[int(rng.integers(len(rows)))]
    if row is f:
        return None
    row["mimic"] = {"joint": jid, "multiplier": 1.0, "offset": 0.0}
    return jid


def _limits_crossed(cfg, rng):
    rows = [r for r in _rows(cfg) if r.get("type") in ("revolute",
                                                        "prismatic")]
    if not rows:
        return None
    row = rows[int(rng.integers(len(rows)))]
    row["lower"], row["upper"] = 0.5, -0.5
    return "lower"


def _row_id(row):
    return row.get("name") or f"{row['parent']}__{row['child']}"


def _mimic_self(cfg, rng):
    """A movable joint naming itself as its mimic master."""
    rows = _movable_rows(cfg)
    if not rows:
        return None
    row = rows[int(rng.integers(len(rows)))]
    jid = _row_id(row)
    row["mimic"] = {"joint": jid, "multiplier": 1.0, "offset": 0.0}
    return jid


def _mimic_cycle(cfg, rng):
    """Two movable joints each naming the other as mimic master."""
    rows = _movable_rows(cfg)
    if len(rows) < 2:
        return None
    i, j = rng.choice(len(rows), size=2, replace=False)
    a, b = rows[int(i)], rows[int(j)]
    a["mimic"] = {"joint": _row_id(b), "multiplier": 1.0, "offset": 0.0}
    b["mimic"] = {"joint": _row_id(a), "multiplier": 1.0, "offset": 0.0}
    return (_row_id(a), _row_id(b))


def _collision_key(cfg, rng):
    cfg.setdefault("collision", {})[BAD] = {"mode": "hull"}
    return BAD


def _coordinate_system(cfg, rng):
    cfg["coordinate_system_links"] = [BAD]
    return BAD


def _mirror_plane(cfg, rng):
    cfg["mirror_limbs"] = [dict(m, plane="zz_plane")
                           for m in cfg.get("mirror_limbs") or []]
    if not cfg["mirror_limbs"]:
        return None
    return "zz_plane"


def _top_level_typo(cfg, rng):
    """A top-level key misspelt, as by hand: its last letter dropped
    (``link_names`` -> ``link_name``), so the setting it held is lost."""
    keys = [str(k) for k in cfg if str(k) not in ("joints", "base")]
    if not keys:
        return None
    key = keys[int(rng.integers(len(keys)))]
    typo = key[:-1]
    cfg[typo] = cfg.pop(key)
    return typo


def _row_key_at_top(cfg, rng):
    """A joints: row key written at the top level (indented one step too
    little)."""
    key = str(rng.choice(["lower", "upper", "mimic", "axis_dir"]))
    cfg[key] = {"mimic": {"joint": BAD}, "axis_dir": [0, 0, 1]}.get(key, 0.5)
    return key


def _name_taken(cfg, rng, built=None):
    """One display name asked for twice: two ``link_names:`` (or two
    ``joint_names:``) values alike, or ``root_link_name`` alike a
    ``link_names:`` value.  The editor refuses the same rename ("'X'
    already names another link", webserver ``/api/rename``).

    Only rows whose child is a link and whose id is a joint of ``built``
    (the build without the fault) are used: a row end naming a sub-assembly
    binds to one of its parts, and a rename keyed by that row's id then
    names nothing, which is no fault (jointcfg.validate docstring)."""
    base = str(cfg.get("base"))
    joints = ({G.joint_id(built, k) for k in built.joints} if built
              else None)
    rows = [r for r in _rows(cfg) if str(r.get("child")) != base
            and (built is None or (str(r.get("child")) in built.links
                                   and _row_id(r) in joints))]
    if len(rows) < 2:
        return None
    i, j = (int(k) for k in rng.choice(len(rows), size=2, replace=False))
    a, b = rows[i], rows[j]
    how = str(rng.choice(["links", "joints", "root"]))
    if how == "joints":
        names = cfg.setdefault("joint_names", {})
        for r in (a, b):
            names[_row_id(r)] = "zz_twin_joint"
        return "zz_twin_joint"
    names = cfg.setdefault("link_names", {})
    names[str(a["child"])] = "zz_twin"
    if how == "links":
        names[str(b["child"])] = "zz_twin"
    else:
        cfg["root_link_name"] = "zz_twin"
    return "zz_twin"


FAULTS = {
    "display name taken": _name_taken,
    "top-level typo": _top_level_typo,
    "row key at the top level": _row_key_at_top,
    "mimic master": _mimic_master,
    "mimic of a fixed joint": _mimic_of_fixed,
    "mirror root": _mirror_root,
    "masses key": _per_link("masses"),
    "densities key": _per_link("densities"),
    "frame_only entry": _per_link("frame_only"),
    "port parent": _port_parent,
    "sensor link": _sensor_link,
    "contact sensor without collision": _contact_without_collision,
    "row child": _row_child,
    "row parent": _row_parent,
    "base": _base,
    "row type": _row_type,
    "up_axis": _up_axis,
    "world_link": _world_link,
    "limits crossed": _limits_crossed,
    "mimic of itself": _mimic_self,
    "mimic cycle": _mimic_cycle,
    "collision key": _collision_key,
    "coordinate system name": _coordinate_system,
    "mirror plane": _mirror_plane,
}


def _check_urdf(urdf):
    if CHECK_URDF is None:
        return []
    run = subprocess.run([CHECK_URDF, str(urdf)], capture_output=True,
                         text=True, timeout=60)
    if run.returncode != 0:
        return [f"check_urdf refused it: {(run.stdout + run.stderr)[-800:]}"]
    return []


def _names(text, token):
    """Whether ``text`` names ``token`` (or one of a tuple of tokens)."""
    tokens = token if isinstance(token, tuple) else (token,)
    return any(t.lower() in text.lower() for t in tokens)


def _warnings(log):
    """The build's WARN lines in ``log``."""
    return "\n".join(line for line in log.splitlines() if "WARN" in line)


def _outcome(pkg, cfg, token):
    """What is wrong with how the build of ``cfg`` treats ``token``."""
    try:
        urdf, log = G.build(pkg, cfg, name="fault")
    except ValueError as e:
        if _names(str(e), token):
            return []
        # a WARN naming the bad value, then a stop on what it led to (a bad
        # `base:` falls back to another root, whose display name a sensor
        # used): the bad value was named before the build stopped
        if _names(_warnings(getattr(e, "build_log", "")), token):
            return []
        return [f"stopped with {type(e).__name__} not naming {token!r}: "
                f"{str(e)[:600]}"]
    except Exception as e:
        return [f"crashed with {type(e).__name__}: {str(e)[:600]}"]
    out = []
    if not _names(log, token):
        out.append(f"built without a word about {token!r}")
    return out + _check_urdf(urdf)


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_a_bad_setting_stops_or_is_named(example, seed, fault):
    pkg = example.pkg
    rng = np.random.default_rng([seed, 31])
    pool = ("rename", "mimic", "mirror", "settings", "frame", "ports",
            "sensors")
    features = [f for f in pool if rng.random() < 0.5]

    def attempt(fs):
        gen = G.generate(example.cfg, example.baseline, seed, features=fs,
                         coordinate_systems=sorted(example.frames))
        cfg = copy.deepcopy(gen.cfg)
        fault_rng = np.random.default_rng([seed, 37])
        if FAULTS[fault] is _name_taken:     # picks what the build has
            token = _name_taken(cfg, fault_rng, example.baseline)
        else:
            token = FAULTS[fault](cfg, fault_rng)
        if token is None:
            return gen, cfg, None, []
        return gen, cfg, token, _outcome(pkg, cfg, token)

    gen, cfg, token, problems = attempt(features)
    if token is None:
        pytest.skip(f"nothing to break as {fault!r} with {features}")
    if not problems:
        return
    small = G.shrink(features, lambda fs: bool(attempt(fs)[3]))
    gen, cfg, token, problems = attempt(small)
    pytest.fail("\n".join([
        f"fault {fault!r} ({token!r}): example {pkg.name}, seed {seed}",
        f"smallest failing features: {gen.describe()}", *problems,
        "joints.yaml:", G.dump(cfg)]))


@pytest.fixture(params=SEEDS)
def seed(request):
    return request.param
