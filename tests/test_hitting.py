"""PettingZoo API tests plus hitting-arena behavior."""

from __future__ import annotations

import numpy as np
from pettingzoo.test import api_test, seed_test
from pettingzoo.test.render_test import render_test

from lab_hitting.env import (
    BATTER,
    CONTACT_OUTCOMES,
    N_BATTER_ACTIONS,
    N_ZONES,
    PITCHER,
    REWARDS,
    classify_swing,
    env,
    scripted_pitch,
)
from lab_hitting.gym_env import BatterGym
from lab_hitting.ppo import ActorCritic, evaluate, train


def test_reward_order():
    assert REWARDS["miss"] == REWARDS["take-strike"]
    assert REWARDS["miss"] < REWARDS["foul"] < REWARDS["in-play"] < REWARDS["fair-hit"]


def test_classify_swing_tiers():
    # pitch middle-middle (4)
    assert classify_swing(4, 0) == "take-strike"
    assert classify_swing(4, 5) == "fair-hit"  # swing same zone
    assert classify_swing(4, 4) == "in-play"  # same height, inside
    assert classify_swing(4, 6) == "in-play"  # same height, outside
    assert classify_swing(4, 2) == "foul"  # same column, high
    assert classify_swing(4, 8) == "foul"  # same column, low
    assert classify_swing(4, 1) == "miss"  # high-inside


def test_pettingzoo_api():
    api_test(env(), num_cycles=100, verbose_progress=False)


def test_pettingzoo_seed():
    seed_test(env, num_cycles=20)


def test_pettingzoo_render():
    render_test(env)


def test_one_pitch_episode():
    arena = env()
    arena.reset(seed=0)
    agents = []
    for agent in arena.agent_iter():
        agents.append(agent)
        _obs, _reward, termination, truncation, _info = arena.last()
        if termination or truncation:
            arena.step(None)
            continue
        arena.step(arena.action_space(agent).sample())
    # pitcher, batter, then a dead pass over both
    assert agents[0] == PITCHER
    assert agents[1] == BATTER
    arena.close()


def test_batter_sees_pitch_location():
    arena = env()
    arena.reset(seed=3)
    assert arena.agent_selection == PITCHER
    arena.step(4)
    obs, _reward, _term, _trunc, info = arena.last()
    assert arena.agent_selection == BATTER
    assert info["pitch_zone"] == 4
    assert int(np.argmax(obs)) == 4
    assert float(obs.sum()) == 1.0
    arena.close()


def test_scripted_pitcher_is_deterministic_given_seed():
    a = env()
    b = env()
    a.reset(seed=11)
    b.reset(seed=11)
    pitch_a = scripted_pitch(a.unwrapped.np_random)
    pitch_b = scripted_pitch(b.unwrapped.np_random)
    assert pitch_a == pitch_b
    a.close()
    b.close()


def test_batter_gym_one_step():
    gym = BatterGym()
    obs, info = gym.reset(seed=2)
    assert obs.shape == (N_ZONES,)
    assert info["pitch_zone"] in range(N_ZONES)
    _obs, reward, terminated, truncated, info = gym.step(0)
    assert terminated is True
    assert truncated is False
    assert info["outcome"] == "take-strike"
    assert reward == REWARDS["take-strike"]
    gym.close()


def test_fair_hit_reward_when_swing_matches_pitch():
    gym = BatterGym()
    obs, info = gym.reset(seed=5)
    pitch = info["pitch_zone"]
    _obs, reward, terminated, _trunc, step_info = gym.step(pitch + 1)
    assert terminated is True
    assert step_info["outcome"] == "fair-hit"
    assert reward == REWARDS["fair-hit"]
    gym.close()


def test_action_space_sizes():
    arena = env()
    arena.reset()
    assert arena.action_space(PITCHER).n == N_ZONES
    assert arena.action_space(BATTER).n == N_BATTER_ACTIONS
    arena.close()


def test_short_ppo_beats_random():
    """Proof the stack learns: fair-hit rate must move vs a random batter."""
    rng_stats = evaluate(400, seed=0, policy=None)
    policy = train(total_steps=8_192, seed=0, log=lambda *_: None)
    trained = evaluate(400, seed=0, policy=policy)
    assert rng_stats.fair_hit_rate < 0.25
    assert trained.fair_hit_rate > rng_stats.fair_hit_rate + 0.25
    assert trained.contact_rate > rng_stats.contact_rate
    # unused import guard for ActorCritic in case eval path needs it
    assert isinstance(policy, ActorCritic)


def test_contact_outcomes_are_the_upper_tiers():
    assert CONTACT_OUTCOMES == frozenset({"foul", "in-play", "fair-hit"})
