"""Bullpen: learning pitcher vs a scripted hunt-heart batter."""

from __future__ import annotations

import numpy as np

from lab_hitting.env import (
    HEART_ZONE,
    PITCHER,
    PITCHER_REWARDS,
    REWARDS,
    classify_swing,
    scripted_swing,
)
from lab_hitting.gym_env import PitcherGym
from lab_hitting.ppo import ActorCritic, evaluate, train


def test_pitcher_reward_order():
    assert PITCHER_REWARDS["fair-hit"] < PITCHER_REWARDS["in-play"]
    assert PITCHER_REWARDS["in-play"] < PITCHER_REWARDS["foul"]
    assert PITCHER_REWARDS["foul"] < PITCHER_REWARDS["miss"]
    assert PITCHER_REWARDS["miss"] == PITCHER_REWARDS["take-strike"]


def test_scripted_batter_always_hunts_the_heart():
    for zone in range(9):
        action = scripted_swing(zone)
        assert action == HEART_ZONE + 1
        assert classify_swing(HEART_ZONE, action) == "fair-hit"


def test_scripted_batter_is_beatable_in_the_corners():
    swing = scripted_swing(None)
    # Corners are not the same row or column as middle-middle.
    for corner in (0, 2, 6, 8):
        assert classify_swing(corner, swing) == "miss"


def test_pitcher_gym_one_step_heart_throw_is_fair_hit():
    gym = PitcherGym()
    obs, _info = gym.reset(seed=0)
    assert obs.shape == (9,)
    _obs, reward, terminated, truncated, info = gym.step(HEART_ZONE)
    assert terminated is True
    assert truncated is False
    assert info["outcome"] == "fair-hit"
    assert reward == PITCHER_REWARDS["fair-hit"]
    gym.close()


def test_pitcher_gym_corner_throw_is_a_miss():
    gym = PitcherGym()
    gym.reset(seed=1)
    _obs, reward, _term, _trunc, info = gym.step(0)
    assert info["outcome"] == "miss"
    assert reward == PITCHER_REWARDS["miss"]
    assert reward > REWARDS["miss"]
    gym.close()


def test_short_pitcher_ppo_beats_random():
    """Proof the pitcher learns: miss rate must move vs a random pitcher."""
    rng_stats = evaluate(400, seed=0, policy=None, role="pitcher")
    policy = train(total_steps=8_192, seed=0, role="pitcher", log=lambda *_: None)
    trained = evaluate(400, seed=0, policy=policy, greedy=True, role="pitcher")
    assert rng_stats.miss_rate < 0.60
    assert trained.miss_rate > rng_stats.miss_rate + 0.25
    assert trained.fair_hit_rate < rng_stats.fair_hit_rate
    assert trained.mean_reward > rng_stats.mean_reward
    assert isinstance(policy, ActorCritic)
    assert policy.n_actions == 9
    assert policy.greedy(np.zeros(9, dtype=np.float32)) in (0, 2, 6, 8)


def test_pitcher_is_first_agent():
    gym = PitcherGym()
    gym.reset(seed=2)
    assert gym._aec.agent_selection == PITCHER
    gym.close()
