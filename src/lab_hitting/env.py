"""Custom PettingZoo AEC one-pitch arena.

Same 3x3 zone for the batting cage (learning batter, scripted pitcher) and the
bullpen (learning pitcher, scripted batter). One pitch per episode. No physics.
"""

from __future__ import annotations

import functools

import gymnasium
import numpy as np
from gymnasium.spaces import Box, Discrete
from gymnasium.utils import seeding
from pettingzoo import AECEnv
from pettingzoo.utils import AgentSelector, wrappers

PITCHER = "pitcher_0"
BATTER = "batter_0"

N_ZONES = 9
TAKE_ACTION = 0
N_BATTER_ACTIONS = 1 + N_ZONES  # take + swing at each zone

ZONE_NAMES = (
    "high-inside",
    "high-middle",
    "high-outside",
    "middle-inside",
    "middle-middle",
    "middle-outside",
    "low-inside",
    "low-middle",
    "low-outside",
)

# miss/take-strike < foul < in-play < fair hit
REWARDS = {
    "miss": 0.0,
    "take-strike": 0.0,
    "foul": 0.15,
    "in-play": 0.40,
    "fair-hit": 1.0,
}

# Pitcher wants the inverse: fair-hit < in-play < foul < miss/take-strike
PITCHER_REWARDS = {
    "fair-hit": 0.0,
    "in-play": 0.25,
    "foul": 0.55,
    "miss": 1.0,
    "take-strike": 1.0,
}

CONTACT_OUTCOMES = frozenset({"foul", "in-play", "fair-hit"})
HEART_ZONE = 4  # middle-middle; scripted batter hunts this location


def zone_row_col(zone: int) -> tuple[int, int]:
    return divmod(int(zone), 3)


def classify_swing(pitch_zone: int, batter_action: int) -> str:
    """Map (pitch, swing) to a readable outcome name."""
    if batter_action == TAKE_ACTION:
        return "take-strike"
    swing_zone = int(batter_action) - 1
    pitch_row, pitch_col = zone_row_col(pitch_zone)
    swing_row, swing_col = zone_row_col(swing_zone)
    if swing_row == pitch_row and swing_col == pitch_col:
        return "fair-hit"
    if swing_row == pitch_row:
        return "in-play"
    if swing_col == pitch_col:
        return "foul"
    return "miss"


def batter_action_name(action: int) -> str:
    if action == TAKE_ACTION:
        return "take"
    return f"swing-{ZONE_NAMES[int(action) - 1]}"


def scripted_pitch(np_random: np.random.Generator) -> int:
    """Uniform random strike. Used when the pitcher does not learn."""
    return int(np_random.integers(0, N_ZONES))


def scripted_swing(pitch_zone: int | None = None) -> int:
    """Always cover the heart (middle-middle). Deterministic hunt; ignores the pitch."""
    return HEART_ZONE + 1


def env(render_mode: str | None = None, *, arena: str = "hitting"):
    """Wrapped AEC env (PettingZoo convention)."""
    internal_render_mode = render_mode if render_mode != "ansi" else "human"
    environment = raw_env(render_mode=internal_render_mode, arena=arena)
    if render_mode == "ansi":
        environment = wrappers.CaptureStdoutWrapper(environment)
    environment = wrappers.AssertOutOfBoundsWrapper(environment)
    environment = wrappers.OrderEnforcingWrapper(environment)
    return environment


class raw_env(AECEnv):
    """Unwrapped hitting arena. Prefer `env()` for training and tests."""

    metadata = {
        "render_modes": ["human", "ansi"],
        "name": "hitting_arena_v0",
        "is_parallelizable": False,
    }

    def __init__(self, render_mode: str | None = None, arena: str = "hitting"):
        super().__init__()
        self.possible_agents = [PITCHER, BATTER]
        self.render_mode = render_mode
        self.arena = arena
        self.np_random, self.np_random_seed = seeding.np_random(None)

        self._observation_spaces = {
            PITCHER: Box(0.0, 1.0, shape=(N_ZONES,), dtype=np.float32),
            BATTER: Box(0.0, 1.0, shape=(N_ZONES,), dtype=np.float32),
        }
        self._action_spaces = {
            PITCHER: Discrete(N_ZONES),
            BATTER: Discrete(N_BATTER_ACTIONS),
        }

        self.pitch_zone: int | None = None
        self.batter_action: int | None = None
        self.outcome: str = ""

    @functools.cache
    def observation_space(self, agent: str):
        return self._observation_spaces[agent]

    @functools.cache
    def action_space(self, agent: str):
        return self._action_spaces[agent]

    def observe(self, agent: str):
        obs = np.zeros(N_ZONES, dtype=np.float32)
        if agent == BATTER and self.pitch_zone is not None:
            obs[self.pitch_zone] = 1.0
        return obs

    def render(self):
        if self.render_mode is None:
            gymnasium.logger.warn(
                "You are calling render without specifying any render mode."
            )
            return None
        text = self._ascii()
        print(text)
        return text if self.render_mode == "ansi" else None

    def close(self):
        return None

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.np_random, self.np_random_seed = seeding.np_random(seed)
        self.agents = self.possible_agents[:]
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: self._info() for agent in self.agents}
        self.pitch_zone = None
        self.batter_action = None
        self.outcome = ""
        self._agent_selector = AgentSelector(self.agents)
        self.agent_selection = self._agent_selector.reset()

    def step(self, action):
        if (
            self.terminations[self.agent_selection]
            or self.truncations[self.agent_selection]
        ):
            self._was_dead_step(action)
            return

        agent = self.agent_selection
        self._cumulative_rewards[agent] = 0.0

        if agent == PITCHER:
            self.pitch_zone = int(action)
            self.batter_action = None
            self.outcome = ""
            self._clear_rewards()
        else:
            self.batter_action = int(action)
            self.outcome = classify_swing(self.pitch_zone, self.batter_action)
            self.rewards[BATTER] = float(REWARDS[self.outcome])
            self.rewards[PITCHER] = float(PITCHER_REWARDS[self.outcome])
            self.terminations = {name: True for name in self.agents}
            self.truncations = {name: False for name in self.agents}

        self.infos = {name: self._info() for name in self.possible_agents}
        self.agent_selection = self._agent_selector.next()
        self._accumulate_rewards()

        if self.render_mode == "human":
            self.render()

    def _info(self) -> dict:
        return {
            "pitch_zone": -1 if self.pitch_zone is None else int(self.pitch_zone),
            "batter_action": -1 if self.batter_action is None else int(self.batter_action),
            "outcome": self.outcome,
        }

    def _ascii(self) -> str:
        pitch = self.pitch_zone
        swing = None if self.batter_action in (None, TAKE_ACTION) else self.batter_action - 1
        grid = [["." for _ in range(3)] for _ in range(3)]
        if pitch is not None:
            r, c = zone_row_col(pitch)
            grid[r][c] = "P"
        if swing is not None:
            r, c = zone_row_col(swing)
            grid[r][c] = "*" if grid[r][c] == "P" else "S"

        pitch_txt = "—" if pitch is None else f"{pitch} {ZONE_NAMES[pitch]}"
        if self.batter_action is None:
            batter_txt = "—"
        else:
            batter_txt = batter_action_name(self.batter_action)
        outcome = self.outcome or "—"
        if self.arena == "bullpen":
            title = "Bullpen — one pitch"
            pitcher_line = f"Pitcher:           zone {pitch_txt}"
            batter_line = f"Batter (scripted): {batter_txt}"
            reward = PITCHER_REWARDS.get(self.outcome, 0.0)
            reward_note = "pitcher reward"
        else:
            title = "Hitting arena — one pitch"
            pitcher_line = f"Pitcher (scripted): zone {pitch_txt}"
            batter_line = f"Batter:            {batter_txt}"
            reward = REWARDS.get(self.outcome, 0.0)
            reward_note = "batter reward"

        lines = [
            title,
            pitcher_line,
            batter_line,
            f"Outcome:           {outcome}   {reward_note}={reward:.2f}",
            "",
            "      inside  middle  outside",
            f"high    {grid[0][0]}       {grid[0][1]}       {grid[0][2]}",
            f"mid     {grid[1][0]}       {grid[1][1]}       {grid[1][2]}",
            f"low     {grid[2][0]}       {grid[2][1]}       {grid[2][2]}",
            "",
            "P = pitch  S = swing  * = both",
        ]
        return "\n".join(lines)
