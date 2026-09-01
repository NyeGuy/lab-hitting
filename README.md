# lab-hitting

PettingZoo training proofs. Not a baseball game, not a nine-inning sim, no Phaser.

- **Cage:** scripted pitcher, learning batter (`hitting train`)
- **Bullpen:** learning pitcher, hunt-heart batter (`hitting train-pitcher`)
- **Roster match:** pick a pitcher *or* a batter, train that side, run a counted at-bat

## Install

Python 3.11+

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Pinned: `pettingzoo==1.27.0`, `gymnasium==1.2.3`, `numpy==2.4.6`. Tiny CPU PPO (no PyTorch).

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
hitting train --pitcher curve --vs contact
hitting train --batter pull --vs fast
hitting match --pitcher fast --batter slugging
hitting match --all
hitting at-bat --pitcher splitter --batter push --seed 0
```

`--vs` is the scripted/frozen other side. `match` / `at-bat` load `runs/pitcher_<name>.npz` and `runs/batter_<name>.npz` when present (`--scripted` to skip).

An at-bat is a real count: balls, strikes, 2-strike fouls continue, then K / BB / in-play / hit.

Pitcher pay: called strike > swinging miss, balls cost, weak in-play is an out. Off-the-plate junk is not a win.

## Measured mixes (scripted vs scripted)

Filled after `hitting match --all` on this machine.

```
(pitchers vs contact / batters vs fast — placeholder, replaced after the run)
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

See [STORIES.md](STORIES.md).
