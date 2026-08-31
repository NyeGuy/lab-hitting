# lab-hitting

PettingZoo hitting arena: **scripted pitcher**, **learning batter**. One pitch per episode. Stack proof, not a baseball game and not a nine-inning sim.

Discrete 3×3 zone. No MuJoCo, no Phaser, no browser client.

Reward order: `miss` / `take-strike` < `foul` < `in-play` < `fair-hit`.

## Install

Python 3.11+

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Pinned deps: `pettingzoo==1.27.0`, `gymnasium==1.2.3`, `numpy==2.4.6`. PPO is a tiny CPU trainer in this repo (no PyTorch).

## Train

```bash
hitting train
```

A short CPU run prints a **random** batter baseline, then PPO rollout stats, then a **trained** eval. Success: `fair-hit` rate is not stuck at random.

```bash
hitting train --steps 16384 --seed 0 --out runs/batter.npz
```

## Eval / random rollout

```bash
hitting eval --random
hitting eval
hitting eval --policy runs/batter.npz --episodes 500
```

## Render one pitch

```bash
hitting render --seed 0
hitting render --random --seed 1
```

Text only: pitch location, swing, outcome.

## Test

```bash
pytest
```

Includes PettingZoo `api_test`, `seed_test`, and `render_test` on the custom AEC env.

## Layout

- `src/lab_hitting/env.py` — custom AEC env (`pitcher_0`, `batter_0`)
- `src/lab_hitting/gym_env.py` — batter-only Gymnasium wrapper; pitcher is auto-scripted
- `src/lab_hitting/ppo.py` — tiny CPU PPO
- `src/lab_hitting/cli.py` — `train` / `eval` / `render`

Pitcher is an AEC agent so the env is honest PettingZoo. It is not trained. Do not look here for Protostar, lab-play, pitching/fielding envs, or extra agents.

See [STORIES.md](STORIES.md).
