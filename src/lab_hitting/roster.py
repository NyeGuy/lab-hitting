"""Roster archetypes with real discrete mechanics (not flavor text).

Pitchers change the ball: arrival location, what the batter reads, and speed.
Batters change contact: pull/push coverage, slugging on the heart, contact
forgiveness, and timing vs changeups.
"""

from __future__ import annotations

from dataclasses import dataclass

from lab_hitting.env import HEART_ZONE, TAKE_ACTION, zone_row_col

PITCHERS = ("fast", "curve", "splitter", "change")
BATTERS = ("pull", "push", "slugging", "contact")

N_STRIKES = 9
BALL_INSIDE = 9
BALL_OUTSIDE = 10
BALL_HIGH = 11
BALL_LOW = 12
N_LOCATIONS = 13

LOCATION_NAMES = (
    "high-inside",
    "high-middle",
    "high-outside",
    "middle-inside",
    "middle-middle",
    "middle-outside",
    "low-inside",
    "low-middle",
    "low-outside",
    "ball-inside",
    "ball-outside",
    "ball-high",
    "ball-low",
)

# Per-pitch shaping. Pitcher must NOT be paid to throw only unhittable junk:
# called strikes beat swinging misses, balls are a cost, weak in-play is an out.
BATTER_PITCH_REWARD = {
    "ball": 0.12,
    "called_strike": -0.12,
    "swinging_strike": -0.22,
    "foul": 0.05,
    "in-play": -0.25,
    "fair-hit": 0.85,
}
PITCHER_PITCH_REWARD = {
    "ball": -0.22,
    "called_strike": 0.38,
    "swinging_strike": 0.22,
    "foul": 0.10,
    "in-play": 0.50,
    "fair-hit": -0.70,
}
K_BONUS_PITCHER = 0.45
K_BONUS_BATTER = -0.45
BB_BONUS_PITCHER = -0.85
BB_BONUS_BATTER = 0.55


@dataclass(frozen=True)
class Pitch:
    name: str
    aim: int
    arrival: int
    read: int
    speed: float


def is_strike(location: int) -> bool:
    return 0 <= int(location) < N_STRIKES


def location_name(location: int) -> str:
    return LOCATION_NAMES[int(location)]


def _clip_to_location(row: int, col: int) -> int:
    if row < 0:
        return BALL_HIGH
    if row > 2:
        return BALL_LOW
    if col < 0:
        return BALL_INSIDE
    if col > 2:
        return BALL_OUTSIDE
    return int(row) * 3 + int(col)


def _break_down_away(aim: int) -> int:
    if not is_strike(aim):
        if aim == BALL_HIGH:
            return BALL_OUTSIDE
        return aim
    row, col = zone_row_col(aim)
    return _clip_to_location(row + 1, col + 1)


def _break_down(aim: int) -> int:
    if not is_strike(aim):
        if aim == BALL_HIGH:
            return 1  # drops into high-middle
        return aim
    row, col = zone_row_col(aim)
    return _clip_to_location(row + 1, col)


def throw_pitch(pitcher: str, aim: int) -> Pitch:
    """Apply the pitcher's mechanical type to an aim location."""
    if pitcher not in PITCHERS:
        raise ValueError(f"unknown pitcher {pitcher!r}; choose from {PITCHERS}")
    aim = int(aim)
    if pitcher == "fast":
        return Pitch("fast", aim, aim, aim, 1.0)
    if pitcher == "change":
        return Pitch("change", aim, aim, aim, 0.45)
    if pitcher == "curve":
        arrival = _break_down_away(aim)
        return Pitch("curve", aim, arrival, aim, 0.65)
    arrival = _break_down(aim)
    return Pitch("splitter", aim, arrival, aim, 0.80)


def _chebyshev(a: int, b: int) -> int:
    if not is_strike(a) or not is_strike(b):
        return 3
    ar, ac = zone_row_col(a)
    br, bc = zone_row_col(b)
    return max(abs(ar - br), abs(ac - bc))


def _coverage_delta(batter: str, arrival: int) -> int:
    """Negative = easier contact. Pull covers inside; push covers outside."""
    if not is_strike(arrival):
        return 0
    _row, col = zone_row_col(arrival)
    if batter == "pull":
        return (-1, 0, 1)[col]
    if batter == "push":
        return (1, 0, -1)[col]
    return 0


def _timing_row_shift(batter: str, speed: float) -> int:
    """Sluggers sit on velocity and are early on changeups."""
    if batter == "slugging" and speed <= 0.5:
        return -1
    return 0


def resolve_contact(pitch: Pitch, batter: str, batter_action: int) -> str:
    """Named pitch outcome after the batter acts."""
    if batter not in BATTERS:
        raise ValueError(f"unknown batter {batter!r}; choose from {BATTERS}")
    if batter_action == TAKE_ACTION:
        return "called_strike" if is_strike(pitch.arrival) else "ball"

    swing = int(batter_action) - 1
    if not is_strike(pitch.arrival):
        return "swinging_strike"

    swing_row, swing_col = zone_row_col(swing)
    swing_row += _timing_row_shift(batter, pitch.speed)
    swung_at = _clip_to_location(swing_row, swing_col)
    if not is_strike(swung_at):
        return "swinging_strike"

    dist = _chebyshev(swung_at, pitch.arrival) + _coverage_delta(batter, pitch.arrival)

    if batter == "slugging":
        heart = pitch.arrival == HEART_ZONE
        if dist <= 0:
            return "fair-hit" if heart else "in-play"
        if dist == 1 and heart:
            return "foul"
        return "swinging_strike"

    if batter == "contact":
        if dist <= 0:
            return "fair-hit"
        if dist == 1:
            return "in-play"
        if dist == 2:
            return "foul"
        return "swinging_strike"

    # pull / push: standard ladder plus coverage
    if dist <= 0:
        return "fair-hit"
    if dist == 1:
        arrival_row, _ = zone_row_col(pitch.arrival)
        swing_r, _ = zone_row_col(swung_at)
        return "in-play" if swing_r == arrival_row else "foul"
    return "swinging_strike"


def scripted_pitcher_aim(pitcher: str, rng) -> int:
    """Mostly strikes in a type-appropriate band. Not a junk-only policy."""
    preferred = {
        "fast": (0, 1, 2, 3, 4, 5, 6, 7, 8),
        "curve": (0, 1, 3, 4),  # break lands in-zone from high/in
        "splitter": (0, 1, 2, 4),  # drop from high / heart
        "change": (1, 3, 4, 5, 7),
    }[pitcher]
    if float(rng.random()) < 0.18:
        return int(rng.choice((BALL_INSIDE, BALL_OUTSIDE, BALL_HIGH, BALL_LOW)))
    return int(preferred[int(rng.integers(0, len(preferred)))])


def scripted_batter_action(batter: str, read: int) -> int:
    """Readable rule. Takes balls; swings in an archetype-shaped band."""
    if not is_strike(read):
        return TAKE_ACTION
    row, col = zone_row_col(read)
    if batter == "contact":
        return read + 1
    if batter == "pull":
        return _clip_to_location(row, 0) + 1
    if batter == "push":
        return _clip_to_location(row, 2) + 1
    # slugging: only offer at the heart / middle-middle look
    if read == HEART_ZONE or (row == 1 and col == 1):
        return HEART_ZONE + 1
    return TAKE_ACTION


def roster_lines() -> list[str]:
    return [
        "Pitchers (action = aim location; type is fixed and changes the ball):",
        "  fast      no break, speed 1.00 — batter reads the arrival",
        "  curve     breaks down-away, speed 0.65 — batter reads the aim",
        "  splitter  drops one row, speed 0.80 — batter reads the aim",
        "  change    no break, speed 0.45 — sluggers swing early",
        "",
        "Batters (action = take or swing a strike zone; type changes contact):",
        "  pull      covers inside, leaks outside",
        "  push      covers outside, leaks inside",
        "  slugging  power only on the heart; takes edges; early on changeups",
        "  contact   more forgiveness; swings the look (vulnerable to break)",
    ]
