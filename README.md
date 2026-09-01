# lab-hitting

PettingZoo training proofs, plus a small batter’s-box UI. Not a nine-inning sim.

- **Cage:** scripted pitcher, learning batter (`hitting train`)
- **Bullpen:** learning pitcher, hunt-heart batter (`hitting train-pitcher`)
- **Roster match:** pick a pitcher *or* a batter, train that side, run a counted at-bat
- **Box viz:** browser UI to pick a pair, play an at-bat, and (locally) start the same PPO train loop

## Install

Python 3.11+

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Pinned: `pettingzoo==1.27.0`, `gymnasium==1.2.3`, `numpy==2.4.6`. Tiny CPU PPO (no PyTorch).

## Batter’s box (browser)

Preview = box viz + scripted/exported policies. Train = local Python API. Vercel cannot run long CPU PPO.

```bash
# UI only (scripted archetypes, or web/public/policies.json if you exported)
cd web
npm install
npm run dev
```

Open http://localhost:3000 — **Batter’s box** tab, pick pitcher + batter, Play at-bat. No CLI required.

```bash
# Local API (train tab, optional Python engine in the box)
hitting serve
```

API is http://127.0.0.1:8765 (`/api/at-bat`, `/api/train/start`, …). After `cd web && npm run build`, `hitting serve` also hosts `web/out`.

```bash
hitting export-policies   # writes web/public/policies.json from runs/*.npz
hitting train --batter pull --vs fast
```

Select the existing 4 pitchers (`fast` / `curve` / `splitter` / `change`) and 4 batters (`pull` / `push` / `slugging` / `contact`). Missing checkpoints fall back to scripted.

## Roster

```bash
hitting roster
```

Pitchers (the ball actually changes):

| name | mechanics |
| --- | --- |
| `fast` | no break, speed 1.00, batter reads the arrival |
| `curve` | breaks down-away, speed 0.65, batter reads the aim |
| `splitter` | drops one row, speed 0.80, batter reads the aim |
| `change` | no break, speed 0.45, sluggers swing early |

Batters (contact actually changes):

| name | mechanics |
| --- | --- |
| `pull` | covers inside, leaks outside |
| `push` | covers outside, leaks inside |
| `slugging` | power on the heart, takes edges, early on changeups |
| `contact` | more forgiveness, swings the look (fooled by break) |

```bash
hitting train --pitcher curve --vs slugging
hitting train --batter pull --vs fast
hitting match --pitcher fast --batter slugging
hitting match --all
hitting at-bat --pitcher fast --batter slugging --seed 3 --scripted
```

`--vs` is the scripted/frozen other side (default: slugging vs a learning pitcher, fast vs a learning batter). `match` / `at-bat` load `runs/pitcher_<name>.npz` and `runs/batter_<name>.npz` when present (`--scripted` to skip).

An at-bat is a real count: balls, strikes, 2-strike fouls continue, then K / BB / in-play / hit.

Pitcher pay: called strike > swinging miss, balls cost, weak in-play is an out. A walk-only junk policy fails the train check (`zone < 0.50`).

## Measured — roster is not flavor text

Scripted vs scripted, 250 at-bats (`hitting match --all --episodes 250 --seed 0`).

Pitchers vs the same **contact** batter (swings the look):

```
fast     vs contact   K 0.000  hit 1.000  out 0.000  zone 0.845  fair-p 0.845
curve    vs contact   K 0.000  hit 0.000  out 1.000  zone 0.845  fair-p 0.000  inplay-p 0.845
splitter vs contact   K 0.000  hit 0.000  out 1.000  zone 0.895  fair-p 0.000  inplay-p 0.845
change   vs contact   K 0.000  hit 1.000  out 0.000  zone 0.845  fair-p 0.845
```

Break (curve/splitter) turns the same swing-the-look rule from a fair hit into a weak out. Zone stays high — not the bullpen “miss=1 / fair-hit=0” collapse.

Batters vs the same **fast** pitcher:

```
fast vs pull      K 0.032  hit 0.488  out 0.480  zone 0.839
fast vs push      K 0.040  hit 0.500  out 0.456  zone 0.823
fast vs slugging  K 0.656  hit 0.340  out 0.000  zone 0.829
fast vs contact   K 0.000  hit 1.000  out 0.000  zone 0.850
```

Pull/push split contact; the slugger takes edges (high K); contact squares the look.

Train one side (`12288` steps, 200 eval AB):

```
hitting train --batter pull --vs fast
random   hit 0.530  K 0.035
trained  hit 0.905  K 0.095
hit delta vs random: +0.375

hitting train --pitcher curve --vs slugging
random   K 0.995  BB 0.005  zone 0.823
trained  K 1.000  BB 0.000  zone 1.000
```

The curve/slugger pair is already a take-the-edges K; training keeps **every pitch in the zone** (no walk-junk collapse).

Example counted at-bat (`hitting at-bat --pitcher fast --batter slugging --seed 3 --scripted`):

```
At-bat  fast vs slugging  count 1-3  result K
  1. fast  aim ball-inside   take  ball           1-0
  2. fast  aim high-outside  take  called_strike  1-1
  3. fast  aim high-inside   take  called_strike  1-2
  4. fast  aim high-inside   take  called_strike  1-3
```

## Cage / bullpen (unchanged)

```bash
hitting train
hitting train-pitcher
```

Cage (`16384` steps): random fair-hit **0.100** → trained **1.000**.

Bullpen hunt-heart (`16384` steps): random miss **0.456** → trained **1.000**. That collapse is why roster pitcher reward no longer pays you to never throw a strike.

## Test

```bash
pytest
```

Browser physics are a port of `roster.py`; `tests/golden_viz.json` pins throw/contact for the UI.

See [STORIES.md](STORIES.md).
