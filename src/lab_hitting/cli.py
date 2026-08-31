"""Small CLI: train, eval/random rollout, text render of one pitch."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lab_hitting.env import BATTER, PITCHER, batter_action_name, env as aec_env
from lab_hitting.env import scripted_pitch, scripted_swing
from lab_hitting.ppo import ActorCritic, evaluate, train

DEFAULT_POLICY = Path("runs/batter.npz")
DEFAULT_PITCHER = Path("runs/pitcher.npz")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="hitting",
        description="PettingZoo cage + bullpen — one learning agent per slice.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    train_p = sub.add_parser("train", help="Train a tiny CPU PPO batter vs a random baseline.")
    train_p.add_argument("--steps", type=int, default=16_384)
    train_p.add_argument("--seed", type=int, default=0)
    train_p.add_argument("--out", type=Path, default=DEFAULT_POLICY)
    train_p.add_argument("--eval-episodes", type=int, default=500)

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

    args = parser.parse_args(argv)
    if args.cmd == "train":
        _cmd_train(args)
    elif args.cmd == "eval":
        _cmd_eval(args)
    elif args.cmd == "render":
        _cmd_render(args)
    elif args.cmd == "train-pitcher":
        _cmd_train_pitcher(args)
    elif args.cmd == "eval-pitcher":
        _cmd_eval_pitcher(args)
    else:
        _cmd_render_pitcher(args)


def _cmd_train(args) -> None:
    print("Random baseline (same eval seed as post-train):")
    random_stats = evaluate(args.eval_episodes, seed=args.seed + 1, policy=None)
    print(random_stats.format("random"))
    print()
    print(f"Training tiny CPU PPO for {args.steps} pitches...")
    policy = train(total_steps=args.steps, seed=args.seed)
    policy.save(args.out)
    print(f"Saved {args.out}")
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


def _maybe_policy(path: Path) -> ActorCritic | None:
    if path.exists():
        return ActorCritic.load(path)
    return None
