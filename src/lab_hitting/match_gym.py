"""Single-agent Gymnasium views of an at-bat (one side learns)."""

from __future__ import annotations

import gymnasium
import numpy as np
from gymnasium.spaces import Discrete

from lab_hitting.atbat import env as atbat_env
from lab_hitting.env import BATTER, PITCHER
from lab_hitting.roster import N_LOCATIONS, scripted_batter_action, scripted_pitcher_aim
from lab_hitting.env import N_BATTER_ACTIONS


class MatchBatterGym(gymnasium.Env):
    """Batter learns; pitcher is scripted (or a frozen policy)."""

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, pitcher: str = "fast", batter: str = "contact", render_mode=None):
        super().__init__()
        self.pitcher_name = pitcher
        self.batter_name = batter
        self.render_mode = render_mode
        self._aec = atbat_env(render_mode=render_mode, pitcher=pitcher, batter=batter)
        self.observation_space = self._aec.observation_space(BATTER)
        self.action_space = Discrete(N_BATTER_ACTIONS)
        self._pitcher_policy = None

    def set_pitcher_policy(self, policy) -> None:
        self._pitcher_policy = policy

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._aec.reset(seed=seed)
        self._throw()
        obs, _, _, _, info = self._aec.last()
        return np.asarray(obs, dtype=np.float32), dict(info)

    def step(self, action):
        self._aec.step(int(action))
        raw = self._aec.unwrapped
        reward = float(raw.rewards[BATTER])
        terminated = bool(raw.terminations[BATTER])
        truncated = bool(raw.truncations[BATTER])
        info = dict(raw.infos[BATTER])
        if not terminated and not truncated:
            self._throw()
        obs = np.asarray(raw.observe(BATTER), dtype=np.float32)
        return obs, reward, terminated, truncated, info

    def _throw(self) -> None:
        assert self._aec.agent_selection == PITCHER
        obs, _, term, trunc, _ = self._aec.last()
        if term or trunc:
            return
        if self._pitcher_policy is None:
            aim = scripted_pitcher_aim(self.pitcher_name, self._aec.unwrapped.np_random)
        else:
            aim = self._pitcher_policy.greedy(obs)
        self._aec.step(int(aim))

    def render(self):
        return self._aec.render()

    def close(self):
        self._aec.close()


class MatchPitcherGym(gymnasium.Env):
    """Pitcher learns; batter is scripted (or a frozen policy)."""

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, pitcher: str = "fast", batter: str = "contact", render_mode=None):
        super().__init__()
        self.pitcher_name = pitcher
        self.batter_name = batter
        self.render_mode = render_mode
        self._aec = atbat_env(render_mode=render_mode, pitcher=pitcher, batter=batter)
        self.observation_space = self._aec.observation_space(PITCHER)
        self.action_space = Discrete(N_LOCATIONS)
        self._batter_policy = None

    def set_batter_policy(self, policy) -> None:
        self._batter_policy = policy

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._aec.reset(seed=seed)
        obs, _, _, _, info = self._aec.last()
        return np.asarray(obs, dtype=np.float32), dict(info)

    def step(self, action):
        self._aec.step(int(action))
        obs_b, _, term, trunc, _ = self._aec.last()
        if not term and not trunc:
            raw = self._aec.unwrapped
            if self._batter_policy is None:
                swing = scripted_batter_action(self.batter_name, raw.pitch.read)
            else:
                swing = self._batter_policy.greedy(obs_b)
            self._aec.step(int(swing))
        raw = self._aec.unwrapped
        reward = float(raw.rewards[PITCHER])
        terminated = bool(raw.terminations[PITCHER])
        truncated = bool(raw.truncations[PITCHER])
        info = dict(raw.infos[PITCHER])
        obs = np.asarray(raw.observe(PITCHER), dtype=np.float32)
        return obs, reward, terminated, truncated, info

    def render(self):
        return self._aec.render()

    def close(self):
        self._aec.close()
