# Stories

Markdown only. This repo is a training proof, not a game.

## Hitting env

As a researcher I can `pip install` this repo and construct a custom PettingZoo AEC environment named for hitting.

The env is one pitch per episode. Actions are discrete. The strike zone is a readable 3×3 grid, not a physics sim.

Outcomes and rewards stay ordered and named: miss / take-strike, foul, in-play, fair hit.

PettingZoo API tests pass on this env.

## Batter learns vs scripted pitcher

As a researcher I can train **only the batter** with a tiny CPU PPO against a **scripted** pitcher (the pitcher does not learn).

A short local `hitting train` run shows contact / fair-hit rate moving versus a random batter. I can eval a trained policy, roll out random, and print one pitch as text.

This is not nine innings, not fielding, and not a second learning agent.

## Bullpen (pitching arena)

As a researcher I can invert the cage: train **only the pitcher** with the same tiny CPU PPO against a **scripted** batter.

The scripted batter is a readable rule: always hunt the heart (middle-middle). The pitcher has something to beat — throw the corners, induce a miss.

A short local `hitting train-pitcher` run shows miss rate moving versus a random pitcher. I can eval, roll out random, and print one bullpen pitch as text.

Same AEC, same discrete zone, no extra agents, no pitch types, no full at-bat.

## Match (later)

Out of scope. Live pitcher vs live batter, pitch types, swing types, and a full at-bat are a later slice. Do not implement them here.
