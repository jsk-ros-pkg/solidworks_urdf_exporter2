# Swing up over the bar (MuJoCo MJX + Brax PPO)

The hook robot starts hanging still, pumps itself over the top of the bar
with its arms, and keeps rotating without coming off. In simulation the arms
are 2x longer and 4x heavier than in the CAD (`build_scene.py --arm-length
--arm-mass`). The walkthrough is in
[Collision geometry for simulation](../../../docs/collision.md#4-application-swing-up-with-reinforcement-learning).

| File | What it does |
| --- | --- |
| `build_scene.py` | builds `examples/hook_robot` with sw2robot and writes `models/`: the CPU scene, the MJX scene and the hanging pose |
| `hook_env.py` | the Brax environment (MJX) |
| `train.py` | PPO; three stages, each warm-started from the one before |
| `evaluate.py` | a run from rest in MJX and in CPU MuJoCo: turns, stays on, arm speed, torque |
| `render.py` | a GIF of the CPU run |

```bash
pip install -r requirements.txt     # and sw2robot, for build_scene.py
python build_scene.py
python train.py --out runs/stage1 --steps 30_000_000
python train.py --out runs/stage2 --steps 150_000_000 \
    --restore runs/stage1/params.pkl
python train.py --out runs/stage3 --steps 60_000_000 --episode-s 20 \
    --prog-cap 12 --e-clip 1.2 --restore runs/stage2/params.pkl
python evaluate.py runs/stage3
MUJOCO_GL=egl python render.py runs/stage3
```

The three stages take about 80 min on a single RTX 4080-class GPU.
