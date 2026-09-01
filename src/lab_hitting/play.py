"""Run at-bats and match tables with scripted or frozen policies."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from lab_hitting.atbat import env as atbat_env
from lab_hitting.env import BATTER, PITCHER
from lab_hitting.ppo import ActorCritic
from lab_hitting.roster import (
    BATTERS,
    PITCHERS,
    is_strike,
    location_name,
    scripted_batter_action,
    scripted_pitcher_aim,
)


@dataclass
class MatchStats:
    pitcher: str
    batter: str
    at_bats: int
    k: int = 0
    bb: int = 0
    hit: int = 0
    out: int = 0
    pitches: int = 0
    in_zone: int = 0
    fair_hit_pitches: int = 0
    in_play_pitches: int = 0
    swinging_miss: int = 0
    called_strikes: int = 0
    balls: int = 0
    inside_arrivals: int = 0
    inside_fair: int = 0
    outside_arrivals: int = 0
    outside_fair: int = 0
    results: dict[str, int] = field(default_factory=dict)

    @property
    def k_rate(self) -> float:
        return self.k / max(self.at_bats, 1)

    @property
    def bb_rate(self) -> float:
        return self.bb / max(self.at_bats, 1)

    @property
    def hit_rate(self) -> float:
        return self.hit / max(self.at_bats, 1)

    @property
    def out_rate(self) -> float:
        return self.out / max(self.at_bats, 1)

    @property
    def strike_pitch_rate(self) -> float:
        return self.in_zone / max(self.pitches, 1)

    @property
    def fair_hit_pitch_rate(self) -> float:
        return self.fair_hit_pitches / max(self.pitches, 1)

    @property
    def in_play_pitch_rate(self) -> float:
        return self.in_play_pitches / max(self.pitches, 1)

    @property
    def contact_pitch_rate(self) -> float:
        return (self.fair_hit_pitches + self.in_play_pitches) / max(self.pitches, 1)

    def format(self) -> str:
        return (
            f"{self.pitcher:8} vs {self.batter:8}  "
            f"AB {self.at_bats:4d}  "
            f"K {self.k_rate:.3f}  BB {self.bb_rate:.3f}  "
            f"hit {self.hit_rate:.3f}  out {self.out_rate:.3f}  "
            f"zone {self.strike_pitch_rate:.3f}  "
            f"fair-p {self.fair_hit_pitch_rate:.3f}  "
            f"inplay-p {self.in_play_pitch_rate:.3f}"
        )


def _act_pitcher(name: str, obs, policy: ActorCritic | None, rng, aec) -> int:
    if policy is None:
        return scripted_pitcher_aim(name, rng)
    return policy.greedy(obs)


def _act_batter(name: str, obs, policy: ActorCritic | None, aec) -> int:
    if policy is None:
        return scripted_batter_action(name, aec.unwrapped.pitch.read)
    return policy.greedy(obs)


def play_at_bat(
    pitcher: str,
    batter: str,
    *,
    seed: int = 0,
    pitcher_policy: ActorCritic | None = None,
    batter_policy: ActorCritic | None = None,
    render: bool = False,
) -> tuple[str, list[str], dict]:
    environment = atbat_env(
        render_mode="human" if render else None,
        pitcher=pitcher,
        batter=batter,
    )
    environment.reset(seed=seed)
    rng = environment.unwrapped.np_random
    for agent in environment.agent_iter():
        obs, _reward, term, trunc, _info = environment.last()
        if term or trunc:
            environment.step(None)
            continue
        if agent == PITCHER:
            action = _act_pitcher(pitcher, obs, pitcher_policy, rng, environment)
        else:
            action = _act_batter(batter, obs, batter_policy, environment)
        environment.step(action)
    raw = environment.unwrapped
    text = raw.format_at_bat()
    log = list(raw.log)
    info = {
        "result": raw.result,
        "balls": int(raw.balls),
        "strikes": int(raw.strikes),
        "n_pitches": int(raw.n_pitches),
    }
    environment.close()
    return text, log, info


def readable_pitch_outcome(outcome: str) -> str:
    """UI labels: ball / strike / foul / in-play / hit (fair-hit)."""
    if outcome in {"called_strike", "swinging_strike"}:
        return "strike"
    if outcome == "fair-hit":
        return "hit"
    return outcome


def play_at_bat_trace(
    pitcher: str,
    batter: str,
    *,
    seed: int = 0,
    pitcher_policy: ActorCritic | None = None,
    batter_policy: ActorCritic | None = None,
) -> dict:
    """Same at-bat as play_at_bat, plus a structured pitch list for the box UI."""
    environment = atbat_env(pitcher=pitcher, batter=batter)
    environment.reset(seed=seed)
    rng = environment.unwrapped.np_random
    pitches: list[dict] = []
    for agent in environment.agent_iter():
        obs, _reward, term, trunc, _info = environment.last()
        if term or trunc:
            environment.step(None)
            continue
        if agent == PITCHER:
            action = _act_pitcher(pitcher, obs, pitcher_policy, rng, environment)
        else:
            action = _act_batter(batter, obs, batter_policy, environment)
        environment.step(action)
        if agent == BATTER:
            raw = environment.unwrapped
            assert raw.pitch is not None
            swing_name = (
                "take"
                if raw.batter_action == 0
                else location_name(int(raw.batter_action) - 1)
            )
            pitches.append(
                {
                    "n": int(raw.n_pitches),
                    "name": raw.pitch.name,
                    "aim": int(raw.pitch.aim),
                    "aim_name": location_name(raw.pitch.aim),
                    "read": int(raw.pitch.read),
                    "read_name": location_name(raw.pitch.read),
                    "arrival": int(raw.pitch.arrival),
                    "arrival_name": location_name(raw.pitch.arrival),
                    "speed": float(raw.pitch.speed),
                    "in_zone": bool(is_strike(raw.pitch.arrival)),
                    "batter_action": int(raw.batter_action),
                    "swing": swing_name,
                    "outcome": raw.outcome,
                    "readable": readable_pitch_outcome(raw.outcome),
                    "balls": int(raw.balls),
                    "strikes": int(raw.strikes),
                }
            )
    raw = environment.unwrapped
    text = raw.format_at_bat()
    log = list(raw.log)
    trace = {
        "pitcher": pitcher,
        "batter": batter,
        "seed": int(seed),
        "pitcher_source": "trained" if pitcher_policy is not None else "scripted",
        "batter_source": "trained" if batter_policy is not None else "scripted",
        "result": raw.result,
        "balls": int(raw.balls),
        "strikes": int(raw.strikes),
        "n_pitches": int(raw.n_pitches),
        "text": text,
        "log": log,
        "pitches": pitches,
    }
    environment.close()
    return trace


def policy_inventory() -> dict:
    return {
        "pitchers": {name: policy_path("pitcher", name).exists() for name in PITCHERS},
        "batters": {name: policy_path("batter", name).exists() for name in BATTERS},
    }


def load_pair(pitcher: str, batter: str, *, scripted: bool = False):
    if scripted:
        return None, None
    return maybe_load(policy_path("pitcher", pitcher)), maybe_load(policy_path("batter", batter))


def collect_policies() -> dict:
    payload: dict = {"pitchers": {}, "batters": {}}
    for name in PITCHERS:
        found = maybe_load(policy_path("pitcher", name))
        if found is not None:
            payload["pitchers"][name] = found.to_json()
    for name in BATTERS:
        found = maybe_load(policy_path("batter", name))
        if found is not None:
            payload["batters"][name] = found.to_json()
    return payload


def export_policies_json(path: Path | None = None) -> dict:
    payload = collect_policies()
    dest = path if path is not None else Path("web/public/policies.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def run_match(
    pitcher: str,
    batter: str,
    *,
    at_bats: int = 200,
    seed: int = 0,
    pitcher_policy: ActorCritic | None = None,
    batter_policy: ActorCritic | None = None,
) -> MatchStats:
    stats = MatchStats(pitcher=pitcher, batter=batter, at_bats=at_bats)
    environment = atbat_env(pitcher=pitcher, batter=batter)
    for i in range(at_bats):
        environment.reset(seed=seed + i)
        env_rng = environment.unwrapped.np_random
        for agent in environment.agent_iter():
            obs, _reward, term, trunc, info = environment.last()
            if term or trunc:
                environment.step(None)
                continue
            if agent == PITCHER:
                action = _act_pitcher(pitcher, obs, pitcher_policy, env_rng, environment)
            else:
                action = _act_batter(batter, obs, batter_policy, environment)
            environment.step(action)
            if agent == BATTER:
                raw = environment.unwrapped
                stats.pitches += 1
                if raw.pitch is not None and is_strike(raw.pitch.arrival):
                    stats.in_zone += 1
                    _row, col = divmod(raw.pitch.arrival, 3)
                    if col == 0:
                        stats.inside_arrivals += 1
                    elif col == 2:
                        stats.outside_arrivals += 1
                outcome = raw.outcome
                if outcome == "fair-hit":
                    stats.fair_hit_pitches += 1
                    if raw.pitch is not None and is_strike(raw.pitch.arrival):
                        _r, c = divmod(raw.pitch.arrival, 3)
                        if c == 0:
                            stats.inside_fair += 1
                        elif c == 2:
                            stats.outside_fair += 1
                elif outcome == "in-play":
                    stats.in_play_pitches += 1
                elif outcome == "swinging_strike":
                    stats.swinging_miss += 1
                elif outcome == "called_strike":
                    stats.called_strikes += 1
                elif outcome == "ball":
                    stats.balls += 1
        result = environment.unwrapped.result
        stats.results[result] = stats.results.get(result, 0) + 1
        if result == "K":
            stats.k += 1
        elif result == "BB":
            stats.bb += 1
        elif result == "hit":
            stats.hit += 1
        elif result == "out":
            stats.out += 1
    environment.close()
    return stats


def maybe_load(path: Path) -> ActorCritic | None:
    if path.exists():
        return ActorCritic.load(path)
    return None


def policy_path(role: str, name: str) -> Path:
    return Path("runs") / f"{role}_{name}.npz"


def measure_table(at_bats: int = 200, seed: int = 0) -> list[MatchStats]:
    rows = []
    for pitcher in PITCHERS:
        rows.append(run_match(pitcher, "contact", at_bats=at_bats, seed=seed))
    for batter in BATTERS:
        rows.append(run_match("fast", batter, at_bats=at_bats, seed=seed + 17))
    return rows
