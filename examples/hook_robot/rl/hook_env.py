"""MJX / Brax environment: the hook robot hanging on a bar learns to swing
over the top and keep rotating.

The scene is ``models/scene_mjx.xml`` with ``models/hang.json`` (see
``build_scene.py``).  The policy sets position targets for both arms every
``ctrl_dt``; the physics runs at the model timestep in between.

Observation (12 values): sin / cos of the body pitch, the body's angular
velocity about the bar, the hook's arc centre relative to the bar axis
(x, z), both arm angles and velocities, the previous action, and the
normalised mechanical energy (0 hanging still, 1 enough to reach the top).

Reward per control step:

* ``w_prog`` x the increase of the largest rotation from hanging reached so
  far (rad, either direction), the rate capped at ``prog_cap`` rad/s;
* ``w_half`` for every new half turn of that largest rotation;
* ``w_energy`` x the normalised energy, clipped at ``e_clip``;
* minus ``w_rate`` x the squared change of the arm targets;
* minus ``fall_penalty`` when the hook comes off the bar (its arc centre
  more than ``off_dist`` from the bar axis), which ends the episode.
"""
import json
import math
import os

import jax
import jax.numpy as jnp
import mujoco
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
GRAVITY = 9.81
BASE_BODY = "base_link"
ARM_JOINTS = ("body_1__arm_1", "body_1__arm_2")
# the free joint's angular velocity about world Y (the bar axis)
SPIN_DOF = 4

CTRL_DT = 0.02                  # s
ARM_RANGE = math.pi             # rad, arm target at action +-1
ARM_VMAX = 8.0                  # rad/s, how fast an arm target may move
OFF_DIST = 0.025                # m, arc centre to bar axis = off the bar
# MJX solver settings (fewer iterations than MuJoCo's defaults: faster)
SOLVER_ITERATIONS = 4
LS_ITERATIONS = 8

# start: hanging, turned by up to INIT_SWING; with probability CURR_PROB
# instead a random state with normalised energy in CURR_ENERGY (part swing
# angle, part spin), so the policy also sees the robot going over the top
INIT_SWING = 0.3                # rad
CURR_PROB = 0.25
CURR_ENERGY = (0.5, 1.2)

W_PROG = 10.0
W_HALF = 20.0
W_ENERGY = 1.0
E_CLIP = 1.5
W_RATE = 0.001
FALL_PENALTY = 50.0

# observation scales
SPIN_SCALE = 10.0               # rad/s
DIST_SCALE = 0.03               # m
ARM_SPEED_SCALE = 20.0          # rad/s


def load_hang(models=MODELS):
    """The ``hang.json`` written by ``build_scene.py``."""
    with open(os.path.join(models, "hang.json")) as f:
        return json.load(f)


def quat_y(angle):
    """Quaternion (w, x, y, z) of a rotation about +Y."""
    return jnp.stack([jnp.cos(angle / 2), 0.0 * angle, jnp.sin(angle / 2),
                      0.0 * angle])


def rot_y(angle):
    """Rotation matrix about +Y."""
    c, s = jnp.cos(angle), jnp.sin(angle)
    z, o = 0.0 * angle, 1.0 + 0.0 * angle
    return jnp.stack([jnp.stack([c, z, s]), jnp.stack([z, o, z]),
                      jnp.stack([-s, z, c])])


def pitch_of(xp, rot):
    """Body rotation about world +Y from its rotation matrix."""
    return xp.arctan2(-rot[2, 0], rot[0, 0])


def make_obs(xp, pitch, spin, c_rel, q_arm, qd_arm, prev_a, energy):
    """The observation; shared by the MJX env and the CPU evaluator.

    Parameters
    ----------
    xp : module
        ``jax.numpy`` or ``numpy``.
    pitch, spin : float
        Body rotation about the bar (rad) and its rate (rad/s).
    c_rel : array
        (2,) arc centre minus bar axis, world x and z.
    q_arm, qd_arm : array
        (2,) arm angles and velocities, both in the same (world) sense.
    prev_a : array
        (2,) previous arm targets, normalised.
    energy : float
        Normalised mechanical energy.

    Returns
    -------
    array
        (13,)
    """
    return xp.concatenate([
        xp.stack([xp.sin(pitch), xp.cos(pitch), spin / SPIN_SCALE]),
        c_rel / DIST_SCALE,
        q_arm / ARM_RANGE,
        qd_arm / ARM_SPEED_SCALE,
        prev_a,
        xp.stack([energy]),
    ])


def apply_action(xp, action, prev_a, max_step):
    """Policy output to normalised arm targets, each moving at most
    ``max_step`` from the previous one (the servo speed limit)."""
    a = xp.clip(action, -1.0, 1.0)
    return prev_a + xp.clip(a - prev_a, -max_step, max_step)


class HookEnv(PipelineEnv):
    """Swing up over the bar and keep rotating.

    Parameters
    ----------
    models : str
        Directory with ``scene_mjx.xml`` and ``hang.json``.
    ctrl_dt : float
        Control period (s).
    prog_cap : float or None
        Cap on the rewarded rotation rate (rad/s); None for no cap.
    e_clip : float
        Clip of the energy reward.
    curr_prob : float
        Fraction of resets that start from a random energetic state.
    **kwargs
        Passed to ``PipelineEnv``.
    """

    def __init__(self, models=MODELS, ctrl_dt=CTRL_DT, prog_cap=None,
                 e_clip=E_CLIP, curr_prob=CURR_PROB, **kwargs):
        mj = mujoco.MjModel.from_xml_path(os.path.join(models, "scene_mjx.xml"))
        mj.opt.iterations = SOLVER_ITERATIONS
        mj.opt.ls_iterations = LS_ITERATIONS
        self.mj_model = mj
        n_frames = round(ctrl_dt / mj.opt.timestep)
        super().__init__(mjcf.load_model(mj), backend="mjx",
                         n_frames=n_frames, **kwargs)
        h = load_hang(models)
        self.hang = h
        self.bar_point = jnp.array(h["bar_point_base"])
        self.pitch0 = h["pitch0"]
        self.arc = jnp.array(h["arc_centre"])
        self.bar_h = h["bar_height"]
        self.sign = jnp.array(h["arm_sign"])
        self.mass = h["mass"]
        self.r_com = h["r_com"]
        self.I_bar = h["I_bar"]
        self.base = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)
        ids = [mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, j)
               for j in ARM_JOINTS]
        self.jq = jnp.array([mj.jnt_qposadr[i] for i in ids])
        self.jv = jnp.array([mj.jnt_dofadr[i] for i in ids])
        step_s = n_frames * mj.opt.timestep
        self.max_step = ARM_VMAX * step_s / ARM_RANGE
        self.prog_cap = None if prog_cap is None else prog_cap * step_s
        self.e_clip = e_clip
        self.curr_prob = curr_prob

    @property
    def action_size(self):
        return len(ARM_JOINTS)

    def energy(self, d):
        """Normalised energy: 0 hanging still, 1 = the COM can just reach
        straight above the bar."""
        com = d.subtree_com[self.base]
        potential = self.mass * GRAVITY * (com[2] - self.bar_h)
        kinetic = 0.5 * self.I_bar * d.qvel[SPIN_DOF] ** 2
        mgr = self.mass * GRAVITY * self.r_com
        return (potential + kinetic + mgr) / (2.0 * mgr)

    def measures(self, d):
        """Pitch, arc centre relative to the bar, arm angles, arm speeds."""
        rot = d.xmat[self.base]
        c = d.xpos[self.base] + rot @ self.arc
        c_rel = jnp.array([c[0], c[2] - self.bar_h])
        return (pitch_of(jnp, rot), c_rel, d.qpos[self.jq] * self.sign,
                d.qvel[self.jv] * self.sign)

    def obs(self, d, prev_a):
        pitch, c_rel, q_arm, qd_arm = self.measures(d)
        return make_obs(jnp, pitch, d.qvel[SPIN_DOF], c_rel, q_arm, qd_arm,
                        prev_a, self.energy(d))

    def init_q(self, phi, spin):
        """Hanging pose turned by ``phi`` about the bar, spinning rigidly
        at ``spin`` rad/s."""
        a = self.pitch0 + phi
        p = jnp.array([0.0, 0.0, self.bar_h]) - rot_y(a) @ self.bar_point
        q = jnp.zeros(self.sys.nq).at[:3].set(p).at[3:7].set(quat_y(a))
        r = p - jnp.array([0.0, 0.0, self.bar_h])
        qd = jnp.zeros(self.sys.nv).at[0].set(spin * r[2])
        qd = qd.at[2].set(-spin * r[0]).at[SPIN_DOF].set(spin)
        return q, qd

    def reset(self, rng):
        k_swing, k_e, k_phi, k_dir, k_use = jax.random.split(rng, 5)
        phi = jax.random.uniform(k_swing, (), minval=-INIT_SWING,
                                 maxval=INIT_SWING)
        # energetic start: energy e, an angle whose height needs at most e,
        # the rest as spin in a random direction
        e = jax.random.uniform(k_e, (), minval=CURR_ENERGY[0],
                               maxval=CURR_ENERGY[1])
        phi_max = jnp.arccos(jnp.clip(1.0 - 2.0 * e, -1.0, 1.0))
        phi_c = jax.random.uniform(k_phi, (), minval=-phi_max, maxval=phi_max)
        kinetic = (e - 0.5 * (1.0 - jnp.cos(phi_c))) * 2.0 * (
            self.mass * GRAVITY * self.r_com)
        spin_c = jnp.sqrt(jnp.maximum(2.0 * kinetic / self.I_bar, 0.0)) \
            * jnp.where(jax.random.uniform(k_dir) < 0.5, -1.0, 1.0)
        use_c = jax.random.uniform(k_use) < self.curr_prob
        q, qd = self.init_q(jnp.where(use_c, phi_c, phi),
                            jnp.where(use_c, spin_c, 0.0))
        d = self.pipeline_init(q, qd)
        a0 = jnp.zeros(self.action_size)
        phi = jnp.where(use_c, phi_c, phi)
        # theta: rotation from hanging, unwrapped
        info = {"prev_pitch": self.measures(d)[0], "theta": phi,
                "max_abs": jnp.abs(phi), "prev_a": a0}
        metrics = {"rot_progress": jnp.zeros(()), "fell": jnp.zeros(()),
                   "energy": jnp.zeros(())}
        return State(d, self.obs(d, a0), jnp.zeros(()), jnp.zeros(()),
                     metrics, info)

    def step(self, state, action):
        prev_a = state.info["prev_a"]
        a = apply_action(jnp, action, prev_a, self.max_step)
        d = self.pipeline_step(state.pipeline_state,
                               self.sign * a * ARM_RANGE)
        pitch, c_rel, q_arm, qd_arm = self.measures(d)
        dp = jnp.mod(pitch - state.info["prev_pitch"] + jnp.pi,
                     2 * jnp.pi) - jnp.pi
        theta = state.info["theta"] + dp
        max_abs = jnp.maximum(state.info["max_abs"], jnp.abs(theta))
        prog = max_abs - state.info["max_abs"]
        halves = (jnp.floor(max_abs / jnp.pi)
                  - jnp.floor(state.info["max_abs"] / jnp.pi))
        e = self.energy(d)
        bad = jnp.any(jnp.isnan(d.qpos)) | jnp.any(jnp.isnan(d.qvel))
        done = (jnp.linalg.norm(c_rel) > OFF_DIST) | bad
        prog_r = prog if self.prog_cap is None else jnp.minimum(
            prog, self.prog_cap)
        reward = (W_PROG * prog_r + W_HALF * halves
                  + W_ENERGY * jnp.clip(e, 0.0, self.e_clip)
                  - W_RATE * jnp.sum((a - prev_a) ** 2)
                  - FALL_PENALTY * done)
        reward = jnp.where(bad, -FALL_PENALTY, reward)
        obs = jnp.nan_to_num(make_obs(jnp, pitch, d.qvel[SPIN_DOF], c_rel,
                                      q_arm, qd_arm, a, e))
        info = dict(state.info, prev_pitch=pitch, theta=theta,
                    max_abs=max_abs, prev_a=a)
        # keep the metrics Brax's wrappers add
        metrics = dict(state.metrics, rot_progress=prog / (2 * jnp.pi),
                       fell=done.astype(jnp.float32), energy=e)
        return state.replace(pipeline_state=d, obs=obs, reward=reward,
                             done=done.astype(jnp.float32), metrics=metrics,
                             info=info)
