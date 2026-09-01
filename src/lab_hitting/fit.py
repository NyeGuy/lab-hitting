"""Tiny CPU PPO loop for at-bat gyms (reuses the cage/bullpen trainer guts)."""

from __future__ import annotations

import numpy as np

from lab_hitting.ppo import ActorCritic, _Adam, _ppo_update


def fit_policy(
    make_env,
    *,
    obs_dim: int,
    n_actions: int,
    total_steps: int = 12_288,
    seed: int = 0,
    rollout: int = 2_048,
    epochs: int = 4,
    minibatch: int = 256,
    lr: float = 5e-3,
    clip: float = 0.2,
    entropy_coef: float = 0.02,
    value_coef: float = 0.5,
    log=print,
    should_stop=None,
) -> ActorCritic:
    rng = np.random.default_rng(seed + 1)
    env = make_env()
    policy = ActorCritic(obs_dim=obs_dim, n_actions=n_actions)
    opt_W = _Adam(policy.W.shape, lr)
    opt_b = _Adam(policy.b.shape, lr)
    opt_vW = _Adam(policy.vW.shape, lr)

    obs, _ = env.reset(seed=seed)
    steps_done = 0
    iteration = 0
    while steps_done < total_steps:
        if should_stop is not None and should_stop():
            log(f"stop requested at step {steps_done}")
            break
        n = min(rollout, total_steps - steps_done)
        batch_obs = np.zeros((n, obs_dim), dtype=np.float64)
        batch_act = np.zeros(n, dtype=np.int64)
        batch_logp = np.zeros(n, dtype=np.float64)
        batch_rew = np.zeros(n, dtype=np.float64)
        batch_val = np.zeros(n, dtype=np.float64)
        batch_done = np.zeros(n, dtype=np.bool_)
        results: list[str] = []

        for t in range(n):
            action, logp, value = policy.act(obs, rng)
            next_obs, reward, terminated, truncated, info = env.step(action)
            batch_obs[t] = obs
            batch_act[t] = action
            batch_logp[t] = logp
            batch_rew[t] = reward
            batch_val[t] = value
            batch_done[t] = bool(terminated or truncated)
            if terminated or truncated:
                results.append(str(info.get("result") or ""))
                obs, _ = env.reset()
            else:
                obs = next_obs

        # Monte Carlo returns so a walk is charged to every ball, not just the last.
        ret = np.zeros(n, dtype=np.float64)
        running = 0.0
        for t in range(n - 1, -1, -1):
            if batch_done[t]:
                running = 0.0
            running = batch_rew[t] + 0.97 * running
            ret[t] = running
        adv = ret - batch_val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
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
        finished = max(len(results), 1)
        hits = results.count("hit") / finished
        ks = results.count("K") / finished
        bbs = results.count("BB") / finished
        log(
            f"iter {iteration:02d}  steps {steps_done:6d}  "
            f"AB {len(results):4d}  hit {hits:.3f}  K {ks:.3f}  BB {bbs:.3f}  "
            f"mean-r {batch_rew.mean():.3f}"
        )

    env.close()
    return policy
