"""Train the swing-up policy with Brax PPO on MJX.

Writes ``<out>/config.json``, ``progress.jsonl`` (one line per evaluation),
``params_latest.pkl`` (at every evaluation) and ``params.pkl`` (at the end).
The evaluation episodes during training start near rest.

Three stages, each warm-started from the one before::

    python train.py --out runs/stage1 --steps 30_000_000
    python train.py --out runs/stage2 --steps 150_000_000 \\
        --restore runs/stage1/params.pkl
    python train.py --out runs/stage3 --steps 60_000_000 --episode-s 20 \\
        --prog-cap 12 --e-clip 1.2 --restore runs/stage2/params.pkl
"""
import argparse
import functools
import json
import os
import time

import jax
from brax.io import model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from hook_env import CTRL_DT, E_CLIP, MODELS, HookEnv

POLICY_LAYERS = (128, 128, 128)
VALUE_LAYERS = (256, 256, 256)
NUM_ENVS = 4096
NUM_EVAL_ENVS = 256
EPISODE_S = 10.0
NUM_EVALS = 20
PPO = {"learning_rate": 3e-4, "entropy_cost": 1e-2, "discounting": 0.995,
       "unroll_length": 20, "batch_size": 1024, "num_minibatches": 32,
       "num_updates_per_batch": 4, "reward_scaling": 0.1,
       "clipping_epsilon": 0.2, "gae_lambda": 0.95, "max_grad_norm": 1.0,
       "normalize_observations": True}


def make_networks():
    """The network factory; ``evaluate.py`` builds the same one."""
    return functools.partial(ppo_networks.make_ppo_networks,
                             policy_hidden_layer_sizes=POLICY_LAYERS,
                             value_hidden_layer_sizes=VALUE_LAYERS)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--episode-s", type=float, default=EPISODE_S)
    ap.add_argument("--prog-cap", type=float, default=None,
                    help="cap on the rewarded rotation rate (rad/s)")
    ap.add_argument("--e-clip", type=float, default=E_CLIP)
    ap.add_argument("--restore", default=None, help="params.pkl to start from")
    ap.add_argument("--num-envs", type=int, default=NUM_ENVS)
    ap.add_argument("--num-evals", type=int, default=NUM_EVALS)
    ap.add_argument("--models", default=MODELS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    env_kw = {"models": args.models, "ctrl_dt": CTRL_DT,
              "prog_cap": args.prog_cap, "e_clip": args.e_clip}
    env = HookEnv(**env_kw)
    eval_env = HookEnv(**dict(env_kw, curr_prob=0.0))
    episode_length = round(args.episode_s / CTRL_DT)
    config = dict(vars(args), env_kw=env_kw, episode_length=episode_length,
                  ppo=PPO, jax_devices=str(jax.devices()))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config, f, indent=1)

    t0 = time.time()
    log_path = os.path.join(args.out, "progress.jsonl")

    def progress(step, metrics):
        rec = {"step": int(step), "wall_s": time.time() - t0}
        rec.update({k: float(v) for k, v in metrics.items()
                    if k.startswith("eval/") and getattr(v, "ndim", 0) == 0})
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"step {step:>11d}  {rec['wall_s']:6.0f} s  "
              f"reward {rec.get('eval/episode_reward', float('nan')):8.1f}  "
              f"turns {rec.get('eval/episode_rot_progress', float('nan')):6.2f}"
              f"  fell {rec.get('eval/episode_fell', float('nan')):5.3f}",
              flush=True)

    def save_latest(step, make_policy, params):
        model.save_params(os.path.join(args.out, "params_latest.pkl"), params)

    restore = model.load_params(args.restore) if args.restore else None
    _, params, _ = ppo.train(
        environment=env, eval_env=eval_env, num_timesteps=args.steps,
        num_evals=args.num_evals, episode_length=episode_length,
        action_repeat=1, num_envs=args.num_envs,
        num_eval_envs=NUM_EVAL_ENVS, deterministic_eval=True,
        network_factory=make_networks(), seed=args.seed,
        progress_fn=progress, policy_params_fn=save_latest,
        restore_params=restore, **PPO)
    model.save_params(os.path.join(args.out, "params.pkl"), params)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
