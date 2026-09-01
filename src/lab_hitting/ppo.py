"""Tiny CPU PPO (NumPy). Enough for a one-step discrete hitting proof."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lab_hitting.env import CONTACT_OUTCOMES, N_BATTER_ACTIONS, N_ZONES
from lab_hitting.gym_env import BatterGym, PitcherGym


def _softmax_logits(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    log_probs = shifted - np.log(exp.sum(axis=-1, keepdims=True))
    return probs, log_probs


class _Adam:
    def __init__(self, shape: tuple[int, ...], lr: float):
        self.lr = lr
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)
        self.t = 0

    def step(self, param: np.ndarray, grad: np.ndarray, max_norm: float = 5.0) -> None:
        g = grad.astype(np.float64, copy=False)
        norm = np.linalg.norm(g)
        if norm > max_norm:
            g = g * (max_norm / (norm + 1e-8))
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * (g * g)
        m_hat = self.m / (1.0 - 0.9**self.t)
        v_hat = self.v / (1.0 - 0.999**self.t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)


class ActorCritic:
    """Linear policy and value. Zero-init => uniform (random) batter."""

    def __init__(self, obs_dim: int = N_ZONES, n_actions: int = N_BATTER_ACTIONS):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.W = np.zeros((n_actions, obs_dim), dtype=np.float64)
        self.b = np.zeros(n_actions, dtype=np.float64)
        self.vW = np.zeros(obs_dim, dtype=np.float64)
        self.vb = 0.0

    def _batch(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        return x

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = self._batch(obs)
        return x @ self.W.T + self.b

    def value(self, obs: np.ndarray) -> np.ndarray:
        x = self._batch(obs)
        return x @ self.vW + self.vb

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> tuple[int, float, float]:
        logits = self.logits(obs)[0]
        probs, logp = _softmax_logits(logits)
        action = int(rng.choice(self.n_actions, p=probs))
        return action, float(logp[action]), float(self.value(obs)[0])

    def greedy(self, obs: np.ndarray) -> int:
        return int(np.argmax(self.logits(obs)[0]))

    def to_json(self) -> dict:
        return {
            "obs_dim": int(self.obs_dim),
            "n_actions": int(self.n_actions),
            "W": self.W.tolist(),
            "b": self.b.tolist(),
            "vW": self.vW.tolist(),
            "vb": float(self.vb),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W=self.W, b=self.b, vW=self.vW, vb=np.array([self.vb]))

    @classmethod
    def load(cls, path: str | Path) -> ActorCritic:
        data = np.load(path)
        policy = cls(obs_dim=data["W"].shape[1], n_actions=data["W"].shape[0])
        policy.W = data["W"].astype(np.float64)
        policy.b = data["b"].astype(np.float64)
        policy.vW = data["vW"].astype(np.float64)
        policy.vb = float(data["vb"][0])
        return policy


@dataclass
class EvalStats:
    episodes: int
    mean_reward: float
    fair_hit_rate: float
    contact_rate: float
    miss_rate: float
    outcomes: dict[str, int]

    def format(self, label: str, role: str = "batter") -> str:
        if role == "pitcher":
            return (
                f"{label:16} {self.episodes:4d} pitches | "
                f"miss {self.miss_rate:.3f}  "
                f"fair-hit {self.fair_hit_rate:.3f}  "
                f"mean-r {self.mean_reward:.3f}"
            )
        return (
            f"{label:16} {self.episodes:4d} pitches | "
            f"fair-hit {self.fair_hit_rate:.3f}  "
            f"contact {self.contact_rate:.3f}  "
            f"mean-r {self.mean_reward:.3f}"
        )


def evaluate(
    episodes: int,
    *,
    seed: int = 0,
    policy: ActorCritic | None = None,
    greedy: bool = True,
    role: str = "batter",
) -> EvalStats:
    # Keep the learner RNG independent of the other side's scripted policy.
    rng = np.random.default_rng(seed + 1)
    env = PitcherGym() if role == "pitcher" else BatterGym()
    env.action_space.seed(seed + 1)
    counts: dict[str, int] = {}
    rewards: list[float] = []
    obs, _ = env.reset(seed=seed)
    for _ in range(episodes):
        if policy is None:
            action = int(env.action_space.sample())
        elif greedy:
            action = policy.greedy(obs)
        else:
            action, _, _ = policy.act(obs, rng)
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        outcome = str(info.get("outcome") or "unknown")
        counts[outcome] = counts.get(outcome, 0) + 1
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()
    n = max(len(rewards), 1)
    fair = counts.get("fair-hit", 0) / n
    contact = sum(counts.get(name, 0) for name in CONTACT_OUTCOMES) / n
    miss = counts.get("miss", 0) / n
    return EvalStats(
        episodes=len(rewards),
        mean_reward=float(np.mean(rewards)),
        fair_hit_rate=fair,
        contact_rate=contact,
        miss_rate=miss,
        outcomes=counts,
    )


def train(
    total_steps: int = 16_384,
    *,
    seed: int = 0,
    rollout: int = 2_048,
    epochs: int = 4,
    minibatch: int = 256,
    lr: float = 5e-3,
    clip: float = 0.2,
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
    log=print,
    role: str = "batter",
) -> ActorCritic:
    rng = np.random.default_rng(seed + 1)
    env = PitcherGym() if role == "pitcher" else BatterGym()
    n_actions = N_ZONES if role == "pitcher" else N_BATTER_ACTIONS
    policy = ActorCritic(obs_dim=N_ZONES, n_actions=n_actions)
    opt_W = _Adam(policy.W.shape, lr)
    opt_b = _Adam(policy.b.shape, lr)
    opt_vW = _Adam(policy.vW.shape, lr)

    obs, _ = env.reset(seed=seed)
    steps_done = 0
    iteration = 0
    while steps_done < total_steps:
        n = min(rollout, total_steps - steps_done)
        batch_obs = np.zeros((n, N_ZONES), dtype=np.float64)
        batch_act = np.zeros(n, dtype=np.int64)
        batch_logp = np.zeros(n, dtype=np.float64)
        batch_rew = np.zeros(n, dtype=np.float64)
        batch_val = np.zeros(n, dtype=np.float64)
        outcomes: list[str] = []

        for t in range(n):
            action, logp, value = policy.act(obs, rng)
            next_obs, reward, terminated, truncated, info = env.step(action)
            batch_obs[t] = obs
            batch_act[t] = action
            batch_logp[t] = logp
            batch_rew[t] = reward
            batch_val[t] = value
            outcomes.append(str(info.get("outcome") or ""))
            obs = next_obs
            if terminated or truncated:
                obs, _ = env.reset()

        adv = batch_rew - batch_val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ret = batch_rew

        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, minibatch):
                idx = order[start : start + minibatch]
                _ppo_update(
                    policy,
                    opt_W,
                    opt_b,
                    opt_vW,
                    obs=batch_obs[idx],
                    actions=batch_act[idx],
                    old_logp=batch_logp[idx],
                    advantages=adv[idx],
                    returns=ret[idx],
                    clip=clip,
                    entropy_coef=entropy_coef,
                    value_coef=value_coef,
                )

        steps_done += n
        iteration += 1
        fair = outcomes.count("fair-hit") / n
        contact = sum(outcomes.count(name) for name in CONTACT_OUTCOMES) / n
        miss = outcomes.count("miss") / n
        if role == "pitcher":
            log(
                f"iter {iteration:02d}  steps {steps_done:6d}  "
                f"rollout miss {miss:.3f}  fair-hit {fair:.3f}  "
                f"mean-r {batch_rew.mean():.3f}"
            )
        else:
            log(
                f"iter {iteration:02d}  steps {steps_done:6d}  "
                f"rollout fair-hit {fair:.3f}  contact {contact:.3f}  "
                f"mean-r {batch_rew.mean():.3f}"
            )

    env.close()
    return policy


def _ppo_update(
    policy: ActorCritic,
    opt_W: _Adam,
    opt_b: _Adam,
    opt_vW: _Adam,
    *,
    obs: np.ndarray,
    actions: np.ndarray,
    old_logp: np.ndarray,
    advantages: np.ndarray,
    returns: np.ndarray,
    clip: float,
    entropy_coef: float,
    value_coef: float,
) -> None:
    logits = policy.logits(obs)
    probs, log_probs = _softmax_logits(logits)
    new_logp = log_probs[np.arange(len(actions)), actions]
    ratio = np.exp(new_logp - old_logp)
    unclipped = ratio * advantages
    clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip) * advantages
    use_unclipped = unclipped <= clipped
    # dL/dlogπ for maximizing min(unclipped, clipped)
    dlogp = np.where(use_unclipped, ratio * advantages, 0.0)

    dlogits = -probs
    dlogits[np.arange(len(actions)), actions] += 1.0
    dlogits *= dlogp[:, None]

    # H = -sum π log π;  dH/dlogits_i = -π_i (log π_i + H)
    logp_all = np.log(np.clip(probs, 1e-8, 1.0))
    entropy = -(probs * logp_all).sum(axis=1, keepdims=True)
    dH = -probs * (logp_all + entropy)
    dlogits += entropy_coef * dH
    # dlogits is d(objective)/dlogits; Adam descends a loss = -objective.
    dlogits *= -1.0 / len(actions)

    gW = dlogits.T @ obs
    gb = dlogits.sum(axis=0)

    values = policy.value(obs)
    v_err = (values - returns) / len(actions)
    gvW = value_coef * (v_err @ obs)
    gvb = value_coef * float(v_err.sum())

    opt_W.step(policy.W, gW)
    opt_b.step(policy.b, gb)
    opt_vW.step(policy.vW, gvW)
    policy.vb -= opt_vW.lr * np.clip(gvb, -5.0, 5.0)
