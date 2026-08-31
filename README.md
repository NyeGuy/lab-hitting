# lab-hitting

One-pitch PettingZoo arenas. Stack proof, not a baseball game and not a nine-inning sim.

- **Cage:** scripted pitcher, learning batter (`hitting train`)
- **Bullpen:** learning pitcher, scripted hunt-heart batter (`hitting train-pitcher`)

Discrete 3×3 zone. No MuJoCo, no Phaser, no browser client. Match (live vs live, pitch types, full at-bat) is not this repo slice.

Batter reward order: `miss` / `take-strike` < `foul` < `in-play` < `fair-hit`.

Pitcher reward order: `fair-hit` < `in-play` < `foul` < `miss` / `take-strike`.

## Install

Python 3.11+

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Pinned deps: `pettingzoo==1.27.0`, `gymnasium==1.2.3`, `numpy==2.4.6`. PPO is a tiny CPU trainer in this repo (no PyTorch).

## Cage — train the batter

```bash
hitting train
hitting eval --random
hitting eval
hitting render --seed 0
```

A short CPU run (`hitting train --steps 16384 --seed 0 --eval-episodes 500`):

```
random            500 pitches | fair-hit 0.100  contact 0.504
trained           500 pitches | fair-hit 1.000  contact 1.000
fair-hit delta vs random: +0.900
```

## Bullpen — train the pitcher

Scripted batter always hunts the heart (middle-middle). The pitcher should learn the corners and induce misses.

```bash
hitting train-pitcher
hitting eval-pitcher --random
hitting eval-pitcher
hitting render-pitcher --seed 0
```

Measured on a short CPU run (`hitting train-pitcher --steps 16384 --seed 0 --eval-episodes 500`):

```
random            500 pitches | miss 0.456  fair-hit 0.124  mean-r 0.626
trained           500 pitches | miss 1.000  fair-hit 0.000  mean-r 1.000
miss delta vs random: +0.544
```

## Test

```bash
pytest
```

Includes PettingZoo `api_test`, `seed_test`, and `render_test` on the custom AEC env, plus a short PPO proof for each learner.

## Layout

- `src/lab_hitting/env.py` — custom AEC env (`pitcher_0`, `batter_0`)
- `src/lab_hitting/gym_env.py` — `BatterGym` (scripted pitcher) and `PitcherGym` (scripted batter)
- `src/lab_hitting/ppo.py` — tiny CPU PPO
- `src/lab_hitting/cli.py` — `train` / `eval` / `render` and `*-pitcher`

One learning agent per command. Do not look here for Protostar, lab-play, Match, or extra agents.

See [STORIES.md](STORIES.md).
