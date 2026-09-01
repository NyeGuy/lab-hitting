"""At-bat counts, PettingZoo API, and anti-collapse train check."""

from __future__ import annotations

from pettingzoo.test import api_test, seed_test

from lab_hitting.atbat import BATTER_OBS, PITCHER_OBS, env
from lab_hitting.env import PITCHER, TAKE_ACTION
from lab_hitting.fit import fit_policy
from lab_hitting.match_gym import MatchPitcherGym
from lab_hitting.play import play_at_bat, run_match
from lab_hitting.roster import HEART_ZONE, N_LOCATIONS


def _force_sequence(pitcher: str, batter: str, pitcher_actions, batter_actions):
    arena = env(pitcher=pitcher, batter=batter)
    arena.reset(seed=0)
    pi = 0
    bi = 0
    for agent in arena.agent_iter():
        _obs, _r, term, trunc, _info = arena.last()
        if term or trunc:
            arena.step(None)
            continue
        if agent == PITCHER:
            if pi >= len(pitcher_actions):
                break
            arena.step(pitcher_actions[pi])
            pi += 1
        else:
            if bi >= len(batter_actions):
                break
            arena.step(batter_actions[bi])
            bi += 1
        if arena.unwrapped.result:
            break
    result = arena.unwrapped.result
    balls = arena.unwrapped.balls
    strikes = arena.unwrapped.strikes
    log = list(arena.unwrapped.log)
    arena.close()
    return result, balls, strikes, log


def test_three_called_strikes_is_a_k():
    result, balls, strikes, log = _force_sequence(
        "fast",
        "slugging",
        [0, 2, 8],  # edge strikes; slugger takes
        [TAKE_ACTION, TAKE_ACTION, TAKE_ACTION],
    )
    assert result == "K"
    assert strikes == 3
    assert balls == 0
    assert len(log) == 3


def test_four_balls_is_a_walk():
    result, balls, strikes, _log = _force_sequence(
        "fast",
        "contact",
        [9, 10, 11, 12],
        [TAKE_ACTION, TAKE_ACTION, TAKE_ACTION, TAKE_ACTION],
    )
    assert result == "BB"
    assert balls == 4
    assert strikes == 0


def test_foul_with_two_strikes_does_not_k():
    result, _b, strikes, log = _force_sequence(
        "fast",
        "contact",
        [8, 8, 8],
        [1, 1, 1],  # swing high-inside vs low-outside -> foul (d=2)
    )
    assert "foul" in log[0]
    assert result != "K"
    assert strikes == 2
    assert len(log) == 3


def test_in_play_ends_the_at_bat():
    result, _b, _s, log = _force_sequence(
        "fast",
        "contact",
        [HEART_ZONE],
        [HEART_ZONE + 1],
    )
    assert result == "hit"
    assert len(log) == 1


def test_pettingzoo_api():
    api_test(env(pitcher="fast", batter="contact"), num_cycles=80, verbose_progress=False)


def test_pettingzoo_seed():
    seed_test(lambda: env(pitcher="curve", batter="pull"), num_cycles=20)


def test_play_at_bat_has_a_count_and_result():
    text, log, info = play_at_bat("splitter", "push", seed=0)
    assert "At-bat" in text
    assert info["result"] in {"K", "BB", "hit", "out", "trunc"}
    assert info["balls"] + info["strikes"] >= 0
    assert log


def test_short_pitcher_train_does_not_collapse_off_the_plate():
    def make_env():
        return MatchPitcherGym(pitcher="fast", batter="slugging")

    policy = fit_policy(
        make_env,
        obs_dim=PITCHER_OBS,
        n_actions=N_LOCATIONS,
        total_steps=8_192,
        seed=0,
        log=lambda *_: None,
    )
    trained = run_match("fast", "slugging", at_bats=150, seed=2, pitcher_policy=policy)
    random = run_match("fast", "slugging", at_bats=150, seed=2)
    assert trained.strike_pitch_rate > 0.55
    assert trained.bb_rate < 0.35
    assert trained.contact_pitch_rate + trained.called_strikes / max(trained.pitches, 1) > 0.15
    assert trained.k_rate + trained.out_rate >= random.k_rate + random.out_rate - 0.05
    assert PITCHER_OBS == 4
    assert BATTER_OBS == 16
