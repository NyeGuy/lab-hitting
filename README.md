# lab-hitting

PettingZoo hitting arena: scripted pitcher, learning batter. Stack proof, not a full baseball sim.

| Role | Who |
| --- | --- |
| **Owner** | Cage |
| **Lead** | Forge |
| **CoS** | Nyborg |
| **Merge** | Nye |

**PARKED.** Feature, training, and viz work stay off `main` until Nye or Nyborg reopen the track. Docs-only PRs are OK when assigned. Pipeline, GitHub rules, and how to run: **[PIPELINE.md](PIPELINE.md)**. Cursor agents: **[AGENTS.md](AGENTS.md)**.

PRs [#1](https://github.com/NyeGuy/lab-hitting/pull/1)–[#4](https://github.com/NyeGuy/lab-hitting/pull/4) are **backup restore points**. Leave them open and unmerged.

## Code / layout map

`main` is docs only. There is no `hitting` CLI, no `src/`, and no `web/` on this branch. Training, CLI, and the batter’s-box UI live on the restore-point branches — check one out to run; do not merge it.

| Where | What | Lives on |
| --- | --- | --- |
| `src/lab_hitting/` | PettingZoo AEC cage + bullpen, tiny CPU PPO, roster, CLI (`hitting`) | PRs #1–#4 |
| `src/lab_hitting/serve.py` | Local train/box API (`hitting serve`) | PR #4 |
| `web/` | Next.js batter’s-box + Train tabs (static export) | PR #4 |
| `tests/` | pytest (+ TS golden check in `web/`) | PRs #1–#4 |
| `STORIES.md` | Researcher stories for those slices | PRs #1–#4 |

Stacked restore points (later contains earlier):

1. [#1 cage](https://github.com/NyeGuy/lab-hitting/pull/1) — `hitting train` / `eval` / `render`
2. [#2 bullpen](https://github.com/NyeGuy/lab-hitting/pull/2) — + `train-pitcher` / `eval-pitcher` / `render-pitcher`
3. [#3 roster](https://github.com/NyeGuy/lab-hitting/pull/3) — + `roster` / `match` / `at-bat`
4. [#4 box viz](https://github.com/NyeGuy/lab-hitting/pull/4) — + `web/`, `hitting serve`, `export-policies`

Fullest local run is PR #4 (`cursor/box-viz-0aa6`). Commands and install steps are in [PIPELINE.md](PIPELINE.md#how-to-run-restore-point-checkout-only).

## Out of scope

Satellite Lab, Protostar, and [lab-thrust](https://github.com/NyeGuy/lab-thrust) are other labs. Do not land them here.
