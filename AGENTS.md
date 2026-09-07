# AGENTS.md — lab-hitting

Cursor cloud agents: read this first. Full pipeline: [PIPELINE.md](PIPELINE.md).

## Ownership

Owner **Cage** · Lead **Forge** · CoS **Nyborg** · Merge **Nye**.

Only Nye merges to `main`. You open PRs. You do not merge, close, or rebase other PRs.

## Park rules (current)

This track is **PARKED** until Nye or Nyborg reopen it.

- **Docs-only** when assigned. Markdown on `main` is the allowed change.
- **Do not** change training, viz, gameplay, models, rewards, roster math, or dependencies.
- **Do not** add features.
- **PRs #1–#4 are restore-point backups.** Leave them open/unmerged. Do not close, rewrite, rebase, or force-push:
  - #1 `cursor/hitting-arena-proof-0aa6`
  - #2 `cursor/bullpen-pitcher-0aa6`
  - #3 `cursor/roster-match-0aa6`
  - #4 `cursor/box-viz-0aa6`

## Where the code lives

`main` is a stub (README / PIPELINE / AGENTS). Runnable code is **not** on `main`.

| Surface | On restore-point branches | On `main` |
| --- | --- | --- |
| Python PettingZoo + `hitting` CLI | PRs #1–#4 (`src/lab_hitting/`, `pyproject.toml`) | no |
| Browser box + `hitting serve` | PR #4 (`web/`, `serve.py`) | no |

To **inspect or run** (do not push to these branches):

```bash
git fetch origin
git checkout cursor/box-viz-0aa6    # fullest: train + CLI + web
```

How to run those checkouts: [PIPELINE.md](PIPELINE.md#how-to-run-restore-point-checkout-only). Do not invent scripts that are not in that tree.

## Docs-only PR

1. Branch from current `main` (not from #1–#4).
2. Edit markdown only (`README.md`, `PIPELINE.md`, `AGENTS.md`, or other assigned docs).
3. Commit, push, open a PR against `main`.
4. Do not merge. Do not touch PRs #1–#4.

## Do not touch

- `src/`, `tests/`, `web/`, `pyproject.toml`, `vercel.json` on the restore-point branches
- Satellite Lab, Protostar, lab-thrust, lab-play — other repos, out of scope
- Merge buttons, PR close, force-push of `main` or the four restore branches

If the assignment conflicts with the park, stop and report. Do not “helpfully” land training or viz onto `main`.
