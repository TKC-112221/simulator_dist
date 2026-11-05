"""Hindsight 拡張・チャンク損失・PER 風サンプリング。"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from Agents.MyAgent.training.recording import EpisodeRecord, StepRecord


def rotate_yaw(vector: np.ndarray, yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    x, y, z = vector
    return np.array([c * x - s * y, s * x + c * y, z], dtype=np.float64)


def mirror_xy(vector: np.ndarray) -> np.ndarray:
    return np.array([-vector[0], vector[1], vector[2]], dtype=np.float64)


def _transform_pose(pose: list[float], fn) -> list[float]:
    pos = fn(np.asarray(pose[:3], dtype=np.float64))
    vel = fn(np.asarray(pose[3:6], dtype=np.float64))
    return [*pos.tolist(), *vel.tolist()]


def augment_episode(episode: EpisodeRecord, mode: str = "yaw90") -> EpisodeRecord:
    """回転・鏡映で軌道を増やす。features は再計算しない（オフポリシー近似）。"""
    clone = EpisodeRecord(
        episode_id=f"{episode.episode_id}-{mode}",
        phase=episode.phase,
        policy_version=episode.policy_version,
        source=episode.source,
        meta={**episode.meta, "hindsight": mode},
    )
    if mode == "yaw90":
        fn = lambda v: rotate_yaw(v, math.pi / 2)
    elif mode == "yaw180":
        fn = lambda v: rotate_yaw(v, math.pi)
    elif mode == "mirror":
        fn = mirror_xy
    else:
        raise ValueError(mode)
    for step in episode.steps:
        item = copy.deepcopy(step)
        item.command_pose = _transform_pose(list(item.command_pose), fn)
        item.action_direction = fn(np.asarray(item.action_direction, dtype=np.float64)).tolist()
        clone.append(item)
    return clone


def expand_with_hindsight(episodes: list[EpisodeRecord], modes: tuple[str, ...] = ("yaw90", "mirror")) -> list[EpisodeRecord]:
    out = list(episodes)
    for episode in episodes:
        for mode in modes:
            out.append(augment_episode(episode, mode))
    return out


@dataclass
class PERState:
    """簡易優先度。TD 誤差の絶対値を保持。"""

    priorities: dict[str, float]
    alpha: float = 0.6
    beta: float = 0.5
    eps: float = 1e-3

    def update(self, episode_id: str, td_error: float) -> None:
        self.priorities[episode_id] = abs(float(td_error)) + self.eps

    def sample_indices(self, ids: list[str], count: int, rng=None) -> tuple[list[int], np.ndarray]:
        rng = rng or np.random.default_rng()
        if not ids:
            return [], np.asarray([])
        raw = np.asarray([self.priorities.get(i, 1.0) for i in ids], dtype=np.float64)
        probs = raw ** self.alpha
        probs = probs / max(probs.sum(), 1e-12)
        count = min(count, len(ids))
        chosen = rng.choice(len(ids), size=count, replace=False, p=probs)
        weights = (len(ids) * probs[chosen]) ** (-self.beta)
        weights = weights / max(weights.max(), 1e-12)
        return chosen.tolist(), weights.astype(np.float32)


def chunk_loss(values: torch_tensorish, targets: torch_tensorish, chunk: int = 8) -> float:
    """連続チャンクの平均二乗。呼び出し側で torch Tensor を渡す。"""
    import torch

    values = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
    targets = torch.as_tensor(targets, dtype=torch.float32).reshape(-1)
    n = int(values.numel())
    if n == 0:
        return 0.0
    losses = []
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        losses.append(torch.mean((values[sl] - targets[sl]) ** 2))
    return float(torch.stack(losses).mean().item())


# typing escape for annotation without importing torch at module top for chunk_loss signature
torch_tensorish = object


def mix_rule_selfplay(rule_eps: list, selfplay_eps: list, rule_fraction: float = 0.2, count: int = 8, rng=None):
    rng = rng or np.random.default_rng()
    rule_n = int(round(count * rule_fraction))
    self_n = count - rule_n
    out = []
    if rule_eps and rule_n:
        idx = rng.choice(len(rule_eps), size=min(rule_n, len(rule_eps)), replace=len(rule_eps) < rule_n)
        out.extend(rule_eps[int(i)] for i in np.asarray(idx).reshape(-1))
    if selfplay_eps and self_n:
        idx = rng.choice(len(selfplay_eps), size=min(self_n, len(selfplay_eps)), replace=len(selfplay_eps) < self_n)
        out.extend(selfplay_eps[int(i)] for i in np.asarray(idx).reshape(-1))
    return out
