"""PPO / GAE ユーティリティ。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class PPOConfig:
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 1.0
    gamma: float = 0.99
    lam: float = 0.95
    epochs: int = 4
    minibatch: int = 256


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    rewards = np.asarray(rewards, dtype=np.float64).reshape(-1)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    dones = np.asarray(dones, dtype=np.float64).reshape(-1)
    advantages = np.zeros_like(rewards)
    last = 0.0
    next_value = 0.0
    for index in reversed(range(len(rewards))):
        mask = 1.0 - float(dones[index])
        delta = rewards[index] + gamma * next_value * mask - values[index]
        last = delta + gamma * lam * mask * last
        advantages[index] = last
        next_value = values[index]
    returns = advantages + values
    return advantages.astype(np.float32), returns.astype(np.float32)


def normalize(array: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    return (array - array.mean()) / (array.std() + eps)


def ppo_policy_loss(
    log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantage: torch.Tensor,
    clip_eps: float,
) -> torch.Tensor:
    ratio = torch.exp(log_prob - old_log_prob)
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
    return -torch.min(unclipped, clipped).mean()


def ppo_value_loss(value: torch.Tensor, returns: torch.Tensor, clip_eps: float = 0.0, old_value: torch.Tensor | None = None) -> torch.Tensor:
    if old_value is None or clip_eps <= 0.0:
        return torch.mean((value - returns) ** 2)
    clipped = old_value + torch.clamp(value - old_value, -clip_eps, clip_eps)
    return torch.max((value - returns) ** 2, (clipped - returns) ** 2).mean()


def ppo_update(
    *,
    policy_log_prob_fn,
    value_fn,
    optimizer: torch.optim.Optimizer,
    parameters,
    features_batch,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    old_values: torch.Tensor | None = None,
    config: PPOConfig | None = None,
    extra_loss: torch.Tensor | None = None,
) -> dict[str, float]:
    """policy_log_prob_fn(features, actions) -> (log_prob, entropy)
    value_fn(features) -> value tensor
    features_batch は任意（タプルでも可）。callable にそのまま渡す。
    """
    config = config or PPOConfig()
    n = int(actions.shape[0])
    if n == 0:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

    order = np.random.permutation(n)
    stats = {"policy_loss": [], "value_loss": [], "entropy": []}
    for _ in range(config.epochs):
        for start in range(0, n, config.minibatch):
            index = order[start:start + config.minibatch]
            if len(index) == 0:
                continue
            idx = torch.as_tensor(index, dtype=torch.long)
            feat = _index_features(features_batch, idx)
            act = actions[idx]
            old_lp = old_log_probs[idx]
            adv = advantages[idx]
            ret = returns[idx]
            log_prob, entropy = policy_log_prob_fn(feat, act)
            value = value_fn(feat)
            old_v = None if old_values is None else old_values[idx]
            p_loss = ppo_policy_loss(log_prob, old_lp, adv, config.clip_eps)
            v_loss = ppo_value_loss(value, ret, clip_eps=0.2 if old_v is not None else 0.0, old_value=old_v)
            loss = p_loss + config.value_coef * v_loss - config.entropy_coef * entropy.mean()
            if extra_loss is not None:
                loss = loss + extra_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, config.max_grad_norm)
            optimizer.step()
            stats["policy_loss"].append(float(p_loss.detach().item()))
            stats["value_loss"].append(float(v_loss.detach().item()))
            stats["entropy"].append(float(entropy.detach().mean().item()))
    return {
        "policy_loss": float(np.mean(stats["policy_loss"]) if stats["policy_loss"] else 0.0),
        "value_loss": float(np.mean(stats["value_loss"]) if stats["value_loss"] else 0.0),
        "entropy": float(np.mean(stats["entropy"]) if stats["entropy"] else 0.0),
    }


def _index_features(features_batch, idx: torch.Tensor):
    if isinstance(features_batch, tuple):
        return tuple(_index_features(part, idx) for part in features_batch)
    if isinstance(features_batch, list):
        return [features_batch[int(i)] for i in idx.tolist()]
    return features_batch[idx]
