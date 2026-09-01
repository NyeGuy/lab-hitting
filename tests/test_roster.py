"""Roster mechanics are real: same opponent, different outcome mixes."""

from __future__ import annotations

from lab_hitting.play import run_match
from lab_hitting.roster import (
    HEART_ZONE,
    TAKE_ACTION,
    is_strike,
    resolve_contact,
    scripted_batter_action,
    throw_pitch,
)


def test_fast_arrival_is_aim():
    pitch = throw_pitch("fast", 4)
    assert pitch.arrival == 4
    assert pitch.read == 4
    assert pitch.speed == 1.0


def test_curve_breaks_down_away():
    pitch = throw_pitch("curve", 0)  # high-inside -> middle-middle
    assert pitch.read == 0
    assert pitch.arrival == 4
    assert pitch.speed < 1.0


def test_splitter_drops():
    pitch = throw_pitch("splitter", 1)  # high-middle (row 0) -> middle-middle
    assert pitch.read == 1
    assert pitch.arrival == 4
    assert throw_pitch("splitter", 4).arrival == 7  # heart drops to low-middle


def test_change_is_slow_and_true():
    pitch = throw_pitch("change", 4)
    assert pitch.arrival == 4
    assert pitch.read == 4
    assert pitch.speed < 0.5


def test_contact_squares_the_look_on_a_fastball():
    pitch = throw_pitch("fast", 4)
    assert resolve_contact(pitch, "contact", 5) == "fair-hit"


def test_contact_is_fooled_by_curve_break():
    pitch = throw_pitch("curve", 0)  # reads high-inside, arrives middle-middle
    # swings the look (high-inside)
    assert resolve_contact(pitch, "contact", 1) != "fair-hit"


def test_pull_covers_inside_better_than_outside():
    inside = throw_pitch("fast", 3)  # middle-inside
    outside = throw_pitch("fast", 5)  # middle-outside
    swing_mid = 5  # swing middle-middle
    assert resolve_contact(inside, "pull", swing_mid) in {"fair-hit", "in-play", "foul"}
    # same swing vs outside is a worse result for pull than vs inside
    inside_out = resolve_contact(inside, "pull", swing_mid)
    outside_out = resolve_contact(outside, "pull", swing_mid)
    rank = {"swinging_strike": 0, "foul": 1, "in-play": 2, "fair-hit": 3}
    assert rank[inside_out] >= rank[outside_out]


def test_push_is_the_mirror_of_pull():
    inside = throw_pitch("fast", 3)
    outside = throw_pitch("fast", 5)
    swing_mid = 5
    rank = {"swinging_strike": 0, "foul": 1, "in-play": 2, "fair-hit": 3}
    assert rank[resolve_contact(outside, "push", swing_mid)] >= rank[
        resolve_contact(inside, "push", swing_mid)
    ]


def test_slugger_needs_the_heart():
    heart = throw_pitch("fast", HEART_ZONE)
    corner = throw_pitch("fast", 0)
    assert resolve_contact(heart, "slugging", HEART_ZONE + 1) == "fair-hit"
    assert resolve_contact(corner, "slugging", 1) != "fair-hit"


def test_slugger_is_early_on_a_changeup():
    change = throw_pitch("change", HEART_ZONE)
    # swings the heart but timing shifts the swing up a row
    assert resolve_contact(change, "slugging", HEART_ZONE + 1) != "fair-hit"


def test_scripted_contact_takes_balls():
    assert scripted_batter_action("contact", 11) == TAKE_ACTION  # ball-high
    assert is_strike(4)
    assert scripted_batter_action("contact", 4) == 5


def test_pitchers_vs_contact_are_not_the_same_mix():
    fast = run_match("fast", "contact", at_bats=250, seed=0)
    curve = run_match("curve", "contact", at_bats=250, seed=0)
    splitter = run_match("splitter", "contact", at_bats=250, seed=0)
    change = run_match("change", "contact", at_bats=250, seed=0)
    fair = {
        "fast": fast.fair_hit_pitch_rate,
        "curve": curve.fair_hit_pitch_rate,
        "splitter": splitter.fair_hit_pitch_rate,
        "change": change.fair_hit_pitch_rate,
    }
    # Contact swings the look; break (curve/splitter) must cut fair-hit vs fast.
    assert fair["curve"] < fair["fast"] - 0.03
    assert fair["splitter"] < fair["fast"] - 0.02
    # Not a collapse: every type still throws strikes and allows some contact.
    for row in (fast, curve, splitter, change):
        assert row.strike_pitch_rate > 0.55
        assert row.contact_pitch_rate > 0.05
        assert row.hit_rate + row.out_rate + row.k_rate + row.bb_rate > 0.9


def test_batters_vs_fast_are_not_the_same_mix():
    pull = run_match("fast", "pull", at_bats=250, seed=1)
    push = run_match("fast", "push", at_bats=250, seed=1)
    slug = run_match("fast", "slugging", at_bats=250, seed=1)
    contact = run_match("fast", "contact", at_bats=250, seed=1)
    pull_in = pull.inside_fair / max(pull.inside_arrivals, 1)
    pull_out = pull.outside_fair / max(pull.outside_arrivals, 1)
    push_in = push.inside_fair / max(push.inside_arrivals, 1)
    push_out = push.outside_fair / max(push.outside_arrivals, 1)
    assert pull_in > pull_out
    assert push_out > push_in
    assert contact.hit_rate > slug.hit_rate
    assert slug.k_rate + slug.bb_rate > contact.k_rate  # slugger takes more
    for row in (pull, push, slug, contact):
        assert row.strike_pitch_rate > 0.55
        assert row.contact_pitch_rate > 0.02
