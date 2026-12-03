"""Run a trained policy from rest, in MJX and in CPU MuJoCo.

    python evaluate.py runs/stage3 [--seconds 20]

The robot starts hanging still with its arms down.  MJX runs the training
scene (``scene_mjx.xml``); CPU MuJoCo runs ``scene_cpu.xml``, whose body
and arms collide as meshes.  For each it reports the full turns about the
bar, whether the hook stays on, the arm speed and the servo torque.
Writes ``<run>/eval.json`` and ``<run>/eval_traj.npz`` (the CPU
trajectory, for ``render.py``).
"""
import argparse
import json
import math
import os

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from hook_env import (
    ARM_JOINTS,
    ARM_RANGE,
    BASE_BODY,
    GRAVITY,
    OFF_DIST,
    SPIN_DOF,
    HookEnv,
    apply_action,
    make_obs,
    pitch_of,
)
from train import POLICY_LAYERS, VALUE_LAYERS

EVAL_S = 20.0
REPORT_PERCENTILE = 99
POLICY_KEY = 1


def load_policy(run, env):
    """The deterministic policy of a run (``params.pkl``, else the latest)."""
    path = os.path.join(run, "params.pkl")
    if not os.path.exists(path):
        path = os.path.join(run, "params_latest.pkl")
    net = ppo_networks.make_ppo_networks(
        int(env.observation_size), env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=POLICY_LAYERS,
        value_hidden_layer_sizes=VALUE_LAYERS)
    params = model.load_params(path)
    return jax.jit(ppo_networks.make_inference_fn(net)(params,
                                                      deterministic=True))


def summarise(theta, dt, off_t, arm_speed, torque):
    """The numbers ``eval.json`` reports for one run.

    Parameters
    ----------
    theta : numpy.ndarray
        Rotation from hanging (rad, unwrapped) after each control step.
    dt : float
        Control period (s).
    off_t : float or None
        When the hook came off the bar.
    arm_speed, torque : numpy.ndarray
        Arm joint speeds (rad/s) and servo torques (N m).

    Returns
    -------
    dict
    """
    turns = float(np.abs(theta).max() / (2 * math.pi))
    over = np.flatnonzero(np.abs(theta) > math.pi)
    return {"over_the_top_at_s": float(dt * (over[0] + 1)) if len(over) else None,
            "full_turns": int(turns), "max_rotation_turns": turns,
            "stays_on": off_t is None, "fell_off_at_s": off_t,
            "max_arm_speed_rad_s": float(np.abs(arm_speed).max()),
            "p99_arm_speed_rad_s": float(np.percentile(
                np.abs(arm_speed), REPORT_PERCENTILE)),
            "max_torque_Nm": float(np.abs(torque).max()),
            "p99_torque_Nm": float(np.percentile(np.abs(torque),
                                                 REPORT_PERCENTILE))}


def run_mjx(env, policy, seconds):
    """From rest in MJX; the trajectory stops when the hook comes off."""
    state = env.reset(jax.random.PRNGKey(0))
    q, qd = env.init_q(0.0, 0.0)
    d = env.pipeline_init(q, qd)
    a0 = jnp.zeros(env.action_size)
    state = state.replace(
        pipeline_state=d, obs=env.obs(d, a0),
        info=dict(state.info, prev_pitch=env.measures(d)[0],
                  theta=jnp.zeros(()), max_abs=jnp.zeros(()), prev_a=a0))
    n = round(seconds / float(env.dt))

    def body(carry, _):
        st, key = carry
        key, k = jax.random.split(key)
        action, _ = policy(st.obs, k)
        st = env.step(st, action)
        d = st.pipeline_state
        return (st, key), (st.info["theta"], st.done,
                           d.qvel[env.jv] * env.sign, d.actuator_force)

    scan = jax.jit(lambda s: jax.lax.scan(
        body, (s, jax.random.PRNGKey(POLICY_KEY)), None, length=n)[1])
    theta, done, speed, torque = (np.asarray(x) for x in scan(state))
    off = np.flatnonzero(done > 0)
    off_t = None
    if len(off):
        off_t = float(env.dt) * (off[0] + 1)
        theta, speed, torque = (x[:off[0] + 1] for x in (theta, speed, torque))
    return summarise(theta, float(env.dt), off_t, speed, torque)


def run_cpu(env, policy, seconds, xml):
    """From rest in CPU MuJoCo with the same policy and observation."""
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    h = env.hang
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
           for j in ARM_JOINTS]
    jq = [m.jnt_qposadr[i] for i in ids]
    jv = [m.jnt_dofadr[i] for i in ids]
    sign = np.array(h["arm_sign"])
    arc = np.array(h["arc_centre"])
    mgr = h["mass"] * GRAVITY * h["r_com"]
    q0, qd0 = env.init_q(0.0, 0.0)
    d.qpos[:] = np.asarray(q0)
    d.qvel[:] = np.asarray(qd0)
    mujoco.mj_forward(m, d)
    n_sub = round(float(env.dt) / m.opt.timestep)

    def measures():
        rot = d.xmat[base].reshape(3, 3)
        c = d.xpos[base] + rot @ arc
        energy = (h["mass"] * GRAVITY * (d.subtree_com[base][2]
                                         - h["bar_height"])
                  + 0.5 * h["I_bar"] * d.qvel[SPIN_DOF] ** 2 + mgr) / (2 * mgr)
        return pitch_of(np, rot), np.array([c[0], c[2] - h["bar_height"]]), \
            energy

    prev_a = np.zeros(env.action_size)
    prev_pitch, theta = measures()[0], 0.0
    log = {"theta": [], "speed": [], "torque": [], "qpos": [d.qpos.copy()]}
    off_t = None
    key = jax.random.PRNGKey(POLICY_KEY)
    for _ in range(round(seconds / float(env.dt))):
        pitch, c_rel, energy = measures()
        obs = make_obs(np, pitch, d.qvel[SPIN_DOF], c_rel, d.qpos[jq] * sign,
                       d.qvel[jv] * sign, prev_a, energy)
        action, _ = policy(jnp.asarray(obs, dtype=jnp.float32), key)
        a = apply_action(np, np.asarray(action, dtype=np.float64), prev_a,
                         env.max_step)
        d.ctrl[:] = sign * a * ARM_RANGE
        for _ in range(n_sub):
            mujoco.mj_step(m, d)
            log["speed"].append(d.qvel[jv] * sign)
            log["torque"].append(d.actuator_force.copy())
        pitch, c_rel, _ = measures()
        theta += (pitch - prev_pitch + math.pi) % (2 * math.pi) - math.pi
        prev_pitch, prev_a = pitch, a
        log["theta"].append(theta)
        log["qpos"].append(d.qpos.copy())
        if np.linalg.norm(c_rel) > OFF_DIST:
            off_t = float(d.time)
            break
    out = summarise(np.array(log["theta"]), float(env.dt), off_t,
                    np.array(log["speed"]), np.array(log["torque"]))
    return out, np.array(log["qpos"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--seconds", type=float, default=EVAL_S)
    args = ap.parse_args()
    with open(os.path.join(args.run, "config.json")) as f:
        env_kw = json.load(f)["env_kw"]
    env = HookEnv(**dict(env_kw, curr_prob=0.0))
    policy = load_policy(args.run, env)
    res = {"seconds": args.seconds}
    res["mjx"] = run_mjx(env, policy, args.seconds)
    print("MJX", json.dumps(res["mjx"]), flush=True)
    cpu_xml = os.path.join(env_kw["models"], "scene_cpu.xml")
    res["cpu"], qpos = run_cpu(env, policy, args.seconds, cpu_xml)
    print("CPU", json.dumps(res["cpu"]), flush=True)
    with open(os.path.join(args.run, "eval.json"), "w") as f:
        json.dump(res, f, indent=1)
    np.savez(os.path.join(args.run, "eval_traj.npz"), qpos=qpos,
             ctrl_dt=float(env.dt), scene=cpu_xml)


if __name__ == "__main__":
    main()
