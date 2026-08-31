"""Single-agent Gymnasium view: scripted pitcher, learning batter."""

from __future__ import annotations

import gymnasium
import numpy as np
from gymnasium.spaces import Discrete

from lab_hitting.env import BATTER, N_BATTER_ACTIONS, N_ZONES, PITCHER, env as aec_env
from lab_hitting.env import scripted_pitch


class BatterGym(gymnasium.Env):
    """One-pitch Gymnasium env. Auto-plays the scripted pitcher each reset."""

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, render_mode: str | None = None):
        super().__init__()
        self.render_mode = render_mode
        self._aec = aec_env(render_mode=render_mode)
        self.observation_space = self._aec.observation_space(BATTER)
        self.action_space = Discrete(N_BATTER_ACTIONS)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._aec.reset(seed=seed)
        assert self._aec.agent_selection == PITCHER
        pitch = scripted_pitch(self._aec.unwrapped.np_random)
        self._aec.step(pitch)
        obs, _, _, _, info = self._aec.last()
        assert self._aec.agent_selection == BATTER
        return np.asarray(obs, dtype=np.float32), dict(info)

    def step(self, action):
        self._aec.step(int(action))
        raw = self._aec.unwrapped
        reward = float(raw.rewards[BATTER])
        terminated = bool(raw.terminations[BATTER])
        truncated = bool(raw.truncations[BATTER])
        info = dict(raw.infos[BATTER])
        obs = np.asarray(raw.observe(BATTER), dtype=np.float32)
        return obs, reward, terminated, truncated, info

    def render(self):
        return self._aec.render()

    def close(self):
        self._aec.close()
