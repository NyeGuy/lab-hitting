# Stories

Markdown only. This repo is a training proof, not a game. No batter's-box visualization.

## Hitting env

As a researcher I can `pip install` this repo and construct a custom PettingZoo AEC environment named for hitting.

The cage env is one pitch per episode. Actions are discrete. The strike zone is a readable 3×3 grid, not a physics sim.

Outcomes and rewards stay ordered and named: miss / take-strike, foul, in-play, fair hit.

PettingZoo API tests pass on this env.

## Batter learns vs scripted pitcher

As a researcher I can train **only the batter** with a tiny CPU PPO against a **scripted** pitcher (the pitcher does not learn).

A short local `hitting train` run shows contact / fair-hit rate moving versus a random batter. I can eval a trained policy, roll out random, and print one pitch as text.

This is not nine innings and not fielding.

## Bullpen (pitching arena)

As a researcher I can invert the cage: train **only the pitcher** with the same tiny CPU PPO against a **scripted** batter.

The original hunt-heart bullpen still exists (`hitting train-pitcher`). Prefer the roster slice below when you need counts and pitch types.

## Roster match

As a researcher I pick a pitcher **or** a batter from a small roster and train that side. The other side stays scripted or frozen.

Pitchers are mechanical: **fast**, **curve**, **splitter**, **change** change location, what the batter reads, or speed.

Batters are mechanical: **pull**, **push**, **slugging**, **contact** change coverage, power, timing, or forgiveness.

I can run `hitting match --pitcher fast --batter slugging` and `hitting at-bat --pitcher splitter --batter push --seed 0`.

An at-bat has a real count: balls, strikes, fouls (2-strike fouls do not end it), in-play, walk, strikeout.

Pitcher reward pays for called strikes, strikeouts, and weak in-play outs. Balls cost. A policy that never throws a hittable pitch is a failure, not a success.

Distinct archetypes vs the same opponent produce different outcome mixes. Those numbers live in the README.

## Visualization

As a researcher I can open a browser, pick a roster pitcher and batter, and watch a counted at-bat in a batter’s-box view (plate, 3×3 zone, ball pockets, pitch path, swing, named outcome).

Two modes:

- **Batter’s box (test)** — playable without the CLI. Loads saved `runs/{role}_{name}.npz` (or exported `policies.json`) when present; otherwise scripted archetypes. Outcomes read as ball / strike / foul / in-play / hit / out / K.
- **Train** — pick pitcher or batter, pick archetype, start/stop the existing PettingZoo + tiny PPO loop. This is a local Python API (`hitting serve`). A Vercel preview does not run PPO.

No Phaser. SVG + HTML is enough. Roster math is unchanged.
