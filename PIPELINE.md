# Agentic baseball — lab-hitting pipeline

Dev pipeline for [NyeGuy/lab-hitting](https://github.com/NyeGuy/lab-hitting). This repo is a PettingZoo hitting-arena **stack proof**, not a nine-inning baseball sim.

**Track is PARKED.** Feature, training, and viz work stay on the restore-point PRs until Nye or Nyborg reopen the track. Docs-only PRs are OK when assigned.

## Ownership

| Role | Who | Does |
| --- | --- | --- |
| **Owner** | Cage | Product / arena owner. Sets what this cage is for. |
| **Lead** | Forge | Technical lead for the hitting stack. |
| **CoS** | Nyborg | Chief of staff. Reopens the park; assigns docs or follow-up work. |
| **Merge** | Nye | Only person who merges to `main`. Agents open PRs; they do not merge. |

Nye is also the GitHub owner (`NyeGuy`). Merge authority is Nye even when Cage / Forge / Nyborg assign the work.

## Park rules

- **Parked:** do not change training code, viz, gameplay, models, rewards, roster math, or dependencies.
- **Do not add features** while parked.
- **Docs-only PRs are OK** when Cage / Forge / Nyborg / Nye assign them.
- **PRs [#1](https://github.com/NyeGuy/lab-hitting/pull/1)–[#4](https://github.com/NyeGuy/lab-hitting/pull/4) are backup restore points.** Leave them **open and unmerged**. Do not close, rewrite, rebase, or force-push those branches.
- Unpark only when **Nye or Nyborg** say so. After unpark, still do not merge #1–#4 unless Nye says so.

## What is actually on `main`

`main` is a stub. After this docs PR it holds README / PIPELINE / AGENTS only.

There is **no** `pyproject.toml`, **no** `src/`, **no** `hitting` CLI, and **no** `web/` on `main`. Do not invent install or train scripts for `main`. To run train / CLI / web, check out a restore-point branch (below). Do not merge those branches to get a local run.

## Restore-point backups (leave open)

Stacked slices. Later PRs contain earlier work. All target `main`. All stay open.

| PR | Branch | What it is | Runnable surface |
| --- | --- | --- | --- |
| [#1](https://github.com/NyeGuy/lab-hitting/pull/1) | `cursor/hitting-arena-proof-0aa6` | Cage: scripted pitcher, PPO batter, one pitch / episode | `hitting train` / `eval` / `render` |
| [#2](https://github.com/NyeGuy/lab-hitting/pull/2) | `cursor/bullpen-pitcher-0aa6` | Bullpen: PPO pitcher vs hunt-heart batter | + `hitting train-pitcher` / `eval-pitcher` / `render-pitcher` |
| [#3](https://github.com/NyeGuy/lab-hitting/pull/3) | `cursor/roster-match-0aa6` | Roster archetypes + counted at-bat | + `hitting roster` / `match` / `at-bat`; `train --pitcher` / `--batter` |
| [#4](https://github.com/NyeGuy/lab-hitting/pull/4) | `cursor/box-viz-0aa6` | Batter’s-box browser UI + local train API | + `web/` Next app, `hitting serve`, `hitting export-policies` |

**Fullest local stack = PR #4.** Check it out to run train, CLI, and web together. Still do not merge it.

```bash
git fetch origin
git checkout cursor/box-viz-0aa6    # or hitting-arena-proof / bullpen-pitcher / roster-match
```

## Layout (as it exists on the restore-point branches)

Two surfaces. Python is the training truth. The browser is a box view + local API, not a second RL stack.

```
# on cursor/box-viz-0aa6 (PR #4) — not on main
pyproject.toml                 # package lab-hitting; console script `hitting`
src/lab_hitting/
  env.py                       # PettingZoo AEC (pitcher_0, batter_0), 3×3 zone
  gym_env.py                   # BatterGym / PitcherGym wrappers
  ppo.py                       # tiny CPU PPO (NumPy, no PyTorch)
  fit.py                       # roster-side PPO fit
  roster.py                    # fast/curve/splitter/change · pull/push/slugging/contact
  atbat.py / play.py / match_gym.py
  serve.py                     # local HTTP API (PR #4 only)
  cli.py                       # `hitting` entry (`python -m lab_hitting`)
tests/                         # pytest (PettingZoo api/seed/render + slice tests)
web/                           # Next.js 15 static export (PR #4 only)
  app/                         # Batter’s box + Train tabs
  components/                  # BatterBox, BoxMode, TrainMode
  scripts/check-golden.ts      # TS port of throw/contact fixtures
vercel.json                    # static web/out preview (no PPO)
STORIES.md                     # researcher stories for the parked slices
```

Pinned Python (restore-point `pyproject.toml`): Python ≥ 3.11, `pettingzoo==1.27.0`, `gymnasium==1.2.3`, `numpy==2.4.6`. Dev extra: `pytest==8.4.1`.

## How to run (restore-point checkout only)

Commands below exist on the named branches. They are **not** on `main`.

### Install (PRs #1–#4)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### Train / CLI

**Cage (PR #1+):**

```bash
hitting train
hitting eval --random
hitting eval
hitting render --seed 0
```

**Bullpen (PR #2+):**

```bash
hitting train-pitcher
hitting eval-pitcher --random
hitting eval-pitcher
hitting render-pitcher --seed 0
```

**Roster (PR #3+):**

```bash
hitting roster
hitting train --batter pull --vs fast
hitting train --pitcher curve --vs slugging
hitting match --pitcher fast --batter slugging
hitting match --all
hitting at-bat --pitcher fast --batter slugging --seed 3 --scripted
```

`hitting train` with no `--pitcher` / `--batter` is still the original cage batter. Train one roster side at a time; `--vs` is the scripted/frozen other side.

### Web + local train API (PR #4 only)

```bash
cd web
npm install
npm run dev          # http://localhost:3000 — box tab, no CLI required
```

```bash
hitting serve        # http://127.0.0.1:8765 — train tab + optional Python engine
hitting export-policies   # runs/*.npz → web/public/policies.json
```

After `cd web && npm run build`, `hitting serve` also hosts `web/out` if that directory exists. `npm run start` serves `web/out` on port 3000. `npm run check:golden` checks the TS golden fixtures against `tests/golden_viz.json`.

Vercel preview (when deployed from PR #4) is box viz + scripted/exported policies only. **Vercel cannot run the CPU PPO loop.** Train stays local via `hitting serve`.

### Test (restore-point checkout)

```bash
pytest
```

On PR #4, `pytest` covers cage, bullpen, roster, at-bat, and viz goldens.

## GitHub / PR rules

- Default branch is `main`. Only **Nye** merges to `main`.
- Open a PR for every change. Agents do not merge, close, or rebase other people’s PRs.
- **PRs #1–#4 stay open.** They are the restore-point backups. This pipeline docs PR must not close or rewrite them.
- New work branches off `main` (docs-only while parked) or, after unpark, off the restore-point Nye/Nyborg name — still without merging #1–#4 unless Nye says so.
- Do not force-push `main` or the four restore-point branches (`cursor/hitting-arena-proof-0aa6`, `cursor/bullpen-pitcher-0aa6`, `cursor/roster-match-0aa6`, `cursor/box-viz-0aa6`).
- Do not retarget, rewrite titles/bodies, or “fix up” #1–#4 as part of an unrelated docs PR.
- Keep PRs small and on-assignment. While parked: markdown only.

## Cursor cloud-agent workflow

1. Read [AGENTS.md](AGENTS.md) and this file before editing.
2. Treat the track as **parked** unless the assignment from Nye/Nyborg explicitly unparks it.
3. If assigned docs: branch from current `main`, add/edit markdown only, open a PR, **do not merge**.
4. Do not check out a restore-point branch and commit training/viz/gameplay changes onto it.
5. Do not close, merge, rebase, or rewrite PRs #1–#4.
6. Do not open feature PRs (new env, new trainer, new UI, new deps) while parked.
7. To **inspect** how train / CLI / web work, `git fetch` and `git show` / a local checkout of a restore-point branch is fine. Do not push to those branches.
8. Out of scope stays out of scope (below). Do not pull Satellite Lab or Protostar/lab-thrust into this repo.
9. Stop and report if the assignment conflicts with park rules.

Cloud agents that created #1–#4 already parked those slices as “do not merge.” That instruction still stands.

## Out of scope

This repo is **lab-hitting** only.

| Keep out | Why |
| --- | --- |
| **Satellite Lab** (`satellite-lab-site`, `satellite-lab-play`) | STEC public site / Vercel playground. Different product. |
| **Protostar** (`protostar-game`, `protostar-canon`, `protostar-site`) | Phaser game + canon. Different product. Nye merges those mains separately. |
| **lab-thrust** | Phaser 4 ship-feel POC. Different lab. |
| **lab-play** | Digital Lab Phaser 4 stack proof. Not this cage. |

No Phaser client belongs on `main` while parked. The PR #4 box is SVG/HTML, not Phaser, and it stays on the restore-point branch.

## Related docs

- [README.md](README.md) — ownership box, layout map, parked status.
- [AGENTS.md](AGENTS.md) — short rules for Cursor agents.
- `STORIES.md` — researcher stories; lives on the restore-point branches, not on `main`.
