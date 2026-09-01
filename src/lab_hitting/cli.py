"""Small CLI: train, eval/random rollout, text render of one pitch."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lab_hitting.atbat import BATTER_OBS, PITCHER_OBS
from lab_hitting.env import BATTER, N_BATTER_ACTIONS, PITCHER, batter_action_name, env as aec_env
from lab_hitting.env import scripted_pitch, scripted_swing
from lab_hitting.fit import fit_policy
from lab_hitting.match_gym import MatchBatterGym, MatchPitcherGym
from lab_hitting.play import (
    export_policies_json,
    maybe_load,
    measure_table,
    play_at_bat,
    policy_path,
    run_match,
)
from lab_hitting.ppo import ActorCritic, evaluate, train
from lab_hitting.roster import BATTERS, N_LOCATIONS, PITCHERS, roster_lines
from lab_hitting.serve import DEFAULT_HOST, DEFAULT_PORT, serve

DEFAULT_POLICY = Path("runs/batter.npz")
DEFAULT_PITCHER = Path("runs/pitcher.npz")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="hitting",
        description="PettingZoo cage, bullpen, and roster match — one learner at a time.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("roster", help="List pitcher and batter archetypes (real mechanics).")

    train_p = sub.add_parser("train", help="Train cage batter, or a roster side (--pitcher / --batter).")
    train_p.add_argument("--steps", type=int, default=16_384)
    train_p.add_argument("--seed", type=int, default=0)
    train_p.add_argument("--out", type=Path, default=None)
    train_p.add_argument("--eval-episodes", type=int, default=500)
    train_p.add_argument("--pitcher", choices=PITCHERS, help="Train this pitcher archetype.")
    train_p.add_argument("--batter", choices=BATTERS, help="Train this batter archetype.")
    train_p.add_argument("--vs", default=None, help="Scripted/frozen opponent archetype.")

    eval_p = sub.add_parser("eval", help="Roll out a trained or random batter.")
    eval_p.add_argument("--random", action="store_true", help="Random batter (no policy).")
    eval_p.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    eval_p.add_argument("--episodes", type=int, default=500)
    eval_p.add_argument("--seed", type=int, default=1)
    eval_p.add_argument("--stochastic", action="store_true", help="Sample the policy instead of greedy.")

    render_p = sub.add_parser("render", help="Print one cage pitch as text.")
    render_p.add_argument("--seed", type=int, default=0)
    render_p.add_argument("--random", action="store_true")
    render_p.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    render_p.add_argument("--take", action="store_true", help="Force a take.")

    train_pit = sub.add_parser("train-pitcher", help="Train a tiny CPU PPO pitcher vs a hunt-heart batter.")
    train_pit.add_argument("--steps", type=int, default=16_384)
    train_pit.add_argument("--seed", type=int, default=0)
    train_pit.add_argument("--out", type=Path, default=DEFAULT_PITCHER)
    train_pit.add_argument("--eval-episodes", type=int, default=500)

    eval_pit = sub.add_parser("eval-pitcher", help="Roll out a trained or random pitcher.")
    eval_pit.add_argument("--random", action="store_true", help="Random pitcher (no policy).")
    eval_pit.add_argument("--policy", type=Path, default=DEFAULT_PITCHER)
    eval_pit.add_argument("--episodes", type=int, default=500)
    eval_pit.add_argument("--seed", type=int, default=1)
    eval_pit.add_argument("--stochastic", action="store_true")

    render_pit = sub.add_parser("render-pitcher", help="Print one bullpen pitch as text.")
    render_pit.add_argument("--seed", type=int, default=0)
    render_pit.add_argument("--random", action="store_true")
    render_pit.add_argument("--policy", type=Path, default=DEFAULT_PITCHER)

    match_p = sub.add_parser("match", help="Eval a pitcher/batter pair over many at-bats.")
    match_p.add_argument("--pitcher", choices=PITCHERS, default="fast")
    match_p.add_argument("--batter", choices=BATTERS, default="contact")
    match_p.add_argument("--episodes", type=int, default=200)
    match_p.add_argument("--seed", type=int, default=0)
    match_p.add_argument("--all", action="store_true", help="Print archetype mix table.")
    match_p.add_argument("--scripted", action="store_true", help="Ignore saved policies.")

    ab_p = sub.add_parser("at-bat", help="Print one at-bat with a real count.")
    ab_p.add_argument("--pitcher", choices=PITCHERS, default="fast")
    ab_p.add_argument("--batter", choices=BATTERS, default="contact")
    ab_p.add_argument("--seed", type=int, default=0)
    ab_p.add_argument("--scripted", action="store_true")

    serve_p = sub.add_parser(
        "serve",
        help="Local API for the batter's-box UI (train + optional static web/out).",
    )
    serve_p.add_argument("--host", default=DEFAULT_HOST)
    serve_p.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve_p.add_argument(
        "--static",
        type=Path,
        default=Path("web/out"),
        help="Built Next export to serve at /. Missing is fine; use npm run dev.",
    )

    exp_p = sub.add_parser(
        "export-policies",
        help="Write runs/*.npz as JSON for the browser box (web/public/policies.json).",
    )
    exp_p.add_argument("--out", type=Path, default=Path("web/public/policies.json"))

    args = parser.parse_args(argv)
    if args.cmd == "roster":
        print("\n".join(roster_lines()))
    elif args.cmd == "train":
        _cmd_train(args)
    elif args.cmd == "eval":
        _cmd_eval(args)
    elif args.cmd == "render":
        _cmd_render(args)
    elif args.cmd == "train-pitcher":
        _cmd_train_pitcher(args)
    elif args.cmd == "eval-pitcher":
        _cmd_eval_pitcher(args)
    elif args.cmd == "render-pitcher":
        _cmd_render_pitcher(args)
    elif args.cmd == "match":
        _cmd_match(args)
    elif args.cmd == "serve":
        serve(host=args.host, port=args.port, static_root=args.static)
    elif args.cmd == "export-policies":
        payload = export_policies_json(args.out)
        n_p = len(payload["pitchers"])
        n_b = len(payload["batters"])
        print(f"Wrote {args.out} ({n_p} pitchers, {n_b} batters). Missing checkpoints stay scripted.")
    else:
        _cmd_at_bat(args)


def _cmd_train(args) -> None:
    if args.pitcher and args.batter:
        raise SystemExit("Train one side. Use --vs for the opponent, or hitting match to eval a pair.")
    if args.pitcher:
        _cmd_train_roster_pitcher(args)
        return
    if args.batter:
        _cmd_train_roster_batter(args)
        return
    out = args.out or DEFAULT_POLICY
    print("Random baseline (same eval seed as post-train):")
    random_stats = evaluate(args.eval_episodes, seed=args.seed + 1, policy=None)
    print(random_stats.format("random"))
    print()
    print(f"Training tiny CPU PPO for {args.steps} pitches...")
    policy = train(total_steps=args.steps, seed=args.seed)
    policy.save(out)
    try:
        export_policies_json(Path("web/public/policies.json"))
    except OSError:
        pass
    print(f"Saved {out}")
    print()
    trained = evaluate(args.eval_episodes, seed=args.seed + 1, policy=policy, greedy=True)
    print(trained.format("trained"))
    print()
    delta = trained.fair_hit_rate - random_stats.fair_hit_rate
    print(
        f"fair-hit delta vs random: {delta:+.3f}  "
        f"(contact {trained.contact_rate - random_stats.contact_rate:+.3f})"
    )
    if trained.fair_hit_rate <= random_stats.fair_hit_rate + 0.05:
        raise SystemExit("Train proof failed: fair-hit rate did not move vs random.")


def _cmd_eval(args) -> None:
    if args.random:
        stats = evaluate(args.episodes, seed=args.seed, policy=None)
        print(stats.format("random"))
        return
    if not args.policy.exists():
        raise SystemExit(f"No policy at {args.policy}. Train first or pass --random.")
    policy = ActorCritic.load(args.policy)
    stats = evaluate(args.episodes, seed=args.seed, policy=policy, greedy=not args.stochastic)
    print(stats.format("trained"))


def _cmd_render(args) -> None:
    environment = aec_env(render_mode="human")
    environment.reset(seed=args.seed)
    rng = np.random.default_rng(args.seed + 1)
    policy = None if args.random or args.take else _maybe_policy(args.policy)

    for agent in environment.agent_iter():
        observation, _reward, termination, truncation, _info = environment.last()
        if termination or truncation:
            environment.step(None)
            continue
        if agent == PITCHER:
            action = scripted_pitch(environment.unwrapped.np_random)
        elif args.take:
            action = 0
        elif policy is None:
            if agent == BATTER and not args.random and not args.take:
                print("(no policy file; random batter)")
            action = int(rng.integers(0, environment.action_space(BATTER).n))
        else:
            action = policy.greedy(observation)
        if agent == BATTER:
            print(f"(batter action: {batter_action_name(action)})")
        environment.step(action)
    environment.close()


def _cmd_train_pitcher(args) -> None:
    print("Random baseline (same eval seed as post-train):")
    random_stats = evaluate(args.eval_episodes, seed=args.seed + 1, policy=None, role="pitcher")
    print(random_stats.format("random", role="pitcher"))
    print()
    print(f"Training tiny CPU PPO pitcher for {args.steps} pitches...")
    policy = train(total_steps=args.steps, seed=args.seed, role="pitcher")
    policy.save(args.out)
    print(f"Saved {args.out}")
    print()
    trained = evaluate(args.eval_episodes, seed=args.seed + 1, policy=policy, greedy=True, role="pitcher")
    print(trained.format("trained", role="pitcher"))
    print()
    delta = trained.miss_rate - random_stats.miss_rate
    print(
        f"miss delta vs random: {delta:+.3f}  "
        f"(fair-hit {trained.fair_hit_rate - random_stats.fair_hit_rate:+.3f})"
    )
    if trained.miss_rate <= random_stats.miss_rate + 0.05:
        raise SystemExit("Pitcher proof failed: miss rate did not move vs random.")


def _cmd_eval_pitcher(args) -> None:
    if args.random:
        stats = evaluate(args.episodes, seed=args.seed, policy=None, role="pitcher")
        print(stats.format("random", role="pitcher"))
        return
    if not args.policy.exists():
        raise SystemExit(f"No policy at {args.policy}. Train first or pass --random.")
    policy = ActorCritic.load(args.policy)
    stats = evaluate(
        args.episodes,
        seed=args.seed,
        policy=policy,
        greedy=not args.stochastic,
        role="pitcher",
    )
    print(stats.format("trained", role="pitcher"))


def _cmd_render_pitcher(args) -> None:
    environment = aec_env(render_mode="human", arena="bullpen")
    environment.reset(seed=args.seed)
    rng = np.random.default_rng(args.seed + 1)
    policy = None if args.random else _maybe_policy(args.policy)

    for agent in environment.agent_iter():
        observation, _reward, termination, truncation, _info = environment.last()
        if termination or truncation:
            environment.step(None)
            continue
        if agent == PITCHER:
            if policy is None:
                if not args.random:
                    print("(no policy file; random pitcher)")
                action = int(rng.integers(0, environment.action_space(PITCHER).n))
            else:
                action = policy.greedy(observation)
            print(f"(pitcher action: zone {action})")
        else:
            action = scripted_swing(environment.unwrapped.pitch_zone)
        environment.step(action)
    environment.close()


def _cmd_train_roster_pitcher(args) -> None:
    vs = args.vs or "slugging"
    if vs not in BATTERS:
        raise SystemExit(f"--vs must be a batter archetype: {BATTERS}")
    out = args.out or policy_path("pitcher", args.pitcher)
    print(f"Training pitcher={args.pitcher} vs scripted batter={vs}")
    random_stats = run_match(args.pitcher, vs, at_bats=args.eval_episodes, seed=args.seed + 1)
    print("random   " + random_stats.format())

    def make_env():
        return MatchPitcherGym(pitcher=args.pitcher, batter=vs)

    policy = fit_policy(
        make_env,
        obs_dim=PITCHER_OBS,
        n_actions=N_LOCATIONS,
        total_steps=args.steps,
        seed=args.seed,
    )
    policy.save(out)
    try:
        export_policies_json(Path("web/public/policies.json"))
    except OSError:
        pass
    print(f"Saved {out}")
    trained = run_match(
        args.pitcher,
        vs,
        at_bats=args.eval_episodes,
        seed=args.seed + 1,
        pitcher_policy=policy,
    )
    print("trained  " + trained.format())
    print(
        f"K delta vs random: {trained.k_rate - random_stats.k_rate:+.3f}  "
        f"BB {trained.bb_rate - random_stats.bb_rate:+.3f}  "
        f"zone {trained.strike_pitch_rate:.3f}  "
        f"in-play+hit pitches {trained.contact_pitch_rate:.3f}"
    )
    if trained.strike_pitch_rate < 0.50:
        raise SystemExit("Pitcher collapsed off the plate (zone rate < 0.50).")
    if trained.k_rate + trained.out_rate <= random_stats.k_rate + random_stats.out_rate:
        raise SystemExit("Pitcher did not improve outs/K vs random.")


def _cmd_train_roster_batter(args) -> None:
    vs = args.vs or "fast"
    if vs not in PITCHERS:
        raise SystemExit(f"--vs must be a pitcher archetype: {PITCHERS}")
    out = args.out or policy_path("batter", args.batter)
    print(f"Training batter={args.batter} vs scripted pitcher={vs}")
    random_stats = run_match(vs, args.batter, at_bats=args.eval_episodes, seed=args.seed + 1)
    print("random   " + random_stats.format())

    def make_env():
        return MatchBatterGym(pitcher=vs, batter=args.batter)

    policy = fit_policy(
        make_env,
        obs_dim=BATTER_OBS,
        n_actions=N_BATTER_ACTIONS,
        total_steps=args.steps,
        seed=args.seed,
    )
    policy.save(out)
    try:
        export_policies_json(Path("web/public/policies.json"))
    except OSError:
        pass
    print(f"Saved {out}")
    trained = run_match(
        vs,
        args.batter,
        at_bats=args.eval_episodes,
        seed=args.seed + 1,
        batter_policy=policy,
    )
    print("trained  " + trained.format())
    print(
        f"hit delta vs random: {trained.hit_rate - random_stats.hit_rate:+.3f}  "
        f"BB {trained.bb_rate - random_stats.bb_rate:+.3f}  "
        f"K {trained.k_rate - random_stats.k_rate:+.3f}"
    )
    if trained.hit_rate + trained.bb_rate <= random_stats.hit_rate + random_stats.bb_rate:
        raise SystemExit("Batter did not improve hit+walk vs random.")


def _load_pair(args):
    if getattr(args, "scripted", False):
        return None, None
    return maybe_load(policy_path("pitcher", args.pitcher)), maybe_load(
        policy_path("batter", args.batter)
    )


def _cmd_match(args) -> None:
    if args.all:
        print("Scripted archetype mixes (same opponent per block):")
        for row in measure_table(at_bats=args.episodes, seed=args.seed):
            print(row.format())
        return
    p_pol, b_pol = _load_pair(args)
    stats = run_match(
        args.pitcher,
        args.batter,
        at_bats=args.episodes,
        seed=args.seed,
        pitcher_policy=p_pol,
        batter_policy=b_pol,
    )
    who = []
    who.append("trained pitcher" if p_pol else "scripted pitcher")
    who.append("trained batter" if b_pol else "scripted batter")
    print(" + ".join(who))
    print(stats.format())


def _cmd_at_bat(args) -> None:
    p_pol, b_pol = _load_pair(args)
    text, _log, info = play_at_bat(
        args.pitcher,
        args.batter,
        seed=args.seed,
        pitcher_policy=p_pol,
        batter_policy=b_pol,
        render=False,
    )
    print(text)
    print(f"result={info.get('result')}  final count {info.get('balls')}-{info.get('strikes')}")


def _maybe_policy(path: Path) -> ActorCritic | None:
    if path.exists():
        return ActorCritic.load(path)
    return None

