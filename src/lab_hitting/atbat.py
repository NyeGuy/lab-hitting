"""Count-based at-bat AEC. Roster pitcher vs roster batter. Not a nine-inning sim."""

from __future__ import annotations

import functools

import gymnasium
import numpy as np
from gymnasium.spaces import Box, Discrete
from gymnasium.utils import seeding
from pettingzoo import AECEnv
from pettingzoo.utils import AgentSelector, wrappers

from lab_hitting.env import BATTER, N_BATTER_ACTIONS, PITCHER
from lab_hitting.roster import (
    BATTER_PITCH_REWARD,
    BB_BONUS_BATTER,
    BB_BONUS_PITCHER,
    K_BONUS_BATTER,
    K_BONUS_PITCHER,
    N_LOCATIONS,
    PITCHER_PITCH_REWARD,
    Pitch,
    is_strike,
    location_name,
    resolve_contact,
    throw_pitch,
)

PITCHER_OBS = 4
BATTER_OBS = 2 + N_LOCATIONS + 1  # count + read one-hot + speed
MAX_PITCHES = 12


def env(
    render_mode: str | None = None,
    *,
    pitcher: str = "fast",
    batter: str = "contact",
):
    internal = render_mode if render_mode != "ansi" else "human"
    environment = raw_env(render_mode=internal, pitcher=pitcher, batter=batter)
    if render_mode == "ansi":
        environment = wrappers.CaptureStdoutWrapper(environment)
    environment = wrappers.AssertOutOfBoundsWrapper(environment)
    environment = wrappers.OrderEnforcingWrapper(environment)
    return environment


class raw_env(AECEnv):
    metadata = {
        "render_modes": ["human", "ansi"],
        "name": "atbat_v0",
        "is_parallelizable": False,
    }

    def __init__(
        self,
        render_mode: str | None = None,
        pitcher: str = "fast",
        batter: str = "contact",
    ):
        super().__init__()
        self.possible_agents = [PITCHER, BATTER]
        self.render_mode = render_mode
        self.pitcher_name = pitcher
        self.batter_name = batter
        self.np_random, self.np_random_seed = seeding.np_random(None)

        self._observation_spaces = {
            PITCHER: Box(0.0, 1.0, shape=(PITCHER_OBS,), dtype=np.float32),
            BATTER: Box(0.0, 1.0, shape=(BATTER_OBS,), dtype=np.float32),
        }
        self._action_spaces = {
            PITCHER: Discrete(N_LOCATIONS),
            BATTER: Discrete(N_BATTER_ACTIONS),
        }
        self.balls = 0
        self.strikes = 0
        self.n_pitches = 0
        self.pitch: Pitch | None = None
        self.batter_action: int | None = None
        self.outcome = ""
        self.result = ""
        self.log: list[str] = []

    @functools.cache
    def observation_space(self, agent: str):
        return self._observation_spaces[agent]

    @functools.cache
    def action_space(self, agent: str):
        return self._action_spaces[agent]

    def observe(self, agent: str):
        if agent == PITCHER:
            return np.array(
                [
                    self.balls / 3.0,
                    self.strikes / 2.0,
                    min(self.n_pitches / MAX_PITCHES, 1.0),
                    1.0,
                ],
                dtype=np.float32,
            )
        obs = np.zeros(BATTER_OBS, dtype=np.float32)
        obs[0] = self.balls / 3.0
        obs[1] = self.strikes / 2.0
        if self.pitch is not None:
            obs[2 + self.pitch.read] = 1.0
            obs[-1] = float(self.pitch.speed)
        return obs

    def render(self):
        if self.render_mode is None:
            gymnasium.logger.warn("render() called without render_mode")
            return None
        text = self.format_at_bat()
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
        self.balls = 0
        self.strikes = 0
        self.n_pitches = 0
        self.pitch = None
        self.batter_action = None
        self.outcome = ""
        self.result = ""
        self.log = []
        self.infos = {agent: self._info() for agent in self.agents}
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
            self.pitch = throw_pitch(self.pitcher_name, int(action))
            self.batter_action = None
            self.outcome = ""
            self._clear_rewards()
        else:
            self.batter_action = int(action)
            assert self.pitch is not None
            self.outcome = resolve_contact(self.pitch, self.batter_name, self.batter_action)
            self.n_pitches += 1
            self._apply_count(self.outcome)
            self._record_pitch()
            batter_r = float(BATTER_PITCH_REWARD[self.outcome])
            pitcher_r = float(PITCHER_PITCH_REWARD[self.outcome])
            done = False
            trunc = self.n_pitches >= MAX_PITCHES and self.result == ""
            if self.outcome == "fair-hit":
                self.result = "hit"
                done = True
            elif self.outcome == "in-play":
                self.result = "out"
                done = True
            elif self.strikes >= 3:
                self.result = "K"
                done = True
                batter_r += K_BONUS_BATTER
                pitcher_r += K_BONUS_PITCHER
            elif self.balls >= 4:
                self.result = "BB"
                done = True
                batter_r += BB_BONUS_BATTER
                pitcher_r += BB_BONUS_PITCHER
            elif trunc:
                self.result = "trunc"
            self.rewards[BATTER] = batter_r
            self.rewards[PITCHER] = pitcher_r
            self.terminations = {name: done for name in self.agents}
            self.truncations = {name: (trunc and not done) for name in self.agents}
            if not done and not trunc:
                self.pitch = None
                self.batter_action = None

        self.infos = {name: self._info() for name in self.possible_agents}
        self.agent_selection = self._agent_selector.next()
        self._accumulate_rewards()
        if self.render_mode == "human" and agent == BATTER:
            self.render()

    def _apply_count(self, outcome: str) -> None:
        if outcome == "ball":
            self.balls += 1
        elif outcome in {"called_strike", "swinging_strike"}:
            self.strikes += 1
        elif outcome == "foul" and self.strikes < 2:
            self.strikes += 1

    def _record_pitch(self) -> None:
        assert self.pitch is not None
        swing = "take" if self.batter_action == 0 else f"swing-{location_name(self.batter_action - 1)}"
        self.log.append(
            f"  {self.n_pitches}. {self.pitch.name:8} aim {location_name(self.pitch.aim):14} "
            f"read {location_name(self.pitch.read):14} "
            f"arr {location_name(self.pitch.arrival):14} "
            f"{swing:20} {self.outcome:16} {self.balls}-{self.strikes}"
        )

    def format_at_bat(self) -> str:
        header = (
            f"At-bat  {self.pitcher_name} vs {self.batter_name}  "
            f"count {self.balls}-{self.strikes}"
            + (f"  result {self.result}" if self.result else "")
        )
        body = "\n".join(self.log) if self.log else "  (no pitch yet)"
        return f"{header}\n{body}"

    def _info(self) -> dict:
        pitch = self.pitch
        return {
            "balls": int(self.balls),
            "strikes": int(self.strikes),
            "n_pitches": int(self.n_pitches),
            "outcome": self.outcome,
            "result": self.result,
            "pitcher": self.pitcher_name,
            "batter": self.batter_name,
            "aim": -1 if pitch is None else int(pitch.aim),
            "arrival": -1 if pitch is None else int(pitch.arrival),
            "read": -1 if pitch is None else int(pitch.read),
            "in_zone": False if pitch is None else bool(is_strike(pitch.arrival)),
            "batter_action": -1 if self.batter_action is None else int(self.batter_action),
        }
