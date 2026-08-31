# Stories

Markdown only. This repo is a hitting-arena training proof, not a game.

## Hitting env

As a researcher I can `pip install` this repo and construct a custom PettingZoo AEC environment named for hitting.

The env is one pitch per episode. Actions are discrete. The strike zone is a readable 3×3 grid, not a physics sim.

Outcomes and rewards stay ordered and named: miss / take-strike, foul, in-play, fair hit.

PettingZoo API tests pass on this env.

## Batter learns vs scripted pitcher

As a researcher I can train **only the batter** with a tiny CPU PPO against a **scripted** pitcher (the pitcher does not learn).

A short local `hitting train` run shows contact / fair-hit rate moving versus a random batter. I can eval a trained policy, roll out random, and print one pitch as text.

This is not nine innings, not fielding, and not a second learning agent.

## Pitching arena (placeholder)

Out of scope for this repo.

A later lab may invert the setup: learning pitcher, scripted batter. Do not implement it here. No pitching env, no extra agents, no shared runtime with Protostar or lab-play.
