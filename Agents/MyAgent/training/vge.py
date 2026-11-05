"""Virtual Goal Evaluation。command の物理成分だけを候補化し、予測→critic で選ぶ。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import torch

from Agents.MyAgent.agent import MACRO_OUTPUT_DIM, decode_macro
from Agents.MyAgent.training.rl_policy import as_tensor


# pose(6) + target_enemy(8) が物理成分。aggressiveness 以降は触らない。
PHYSICAL_DIM = 14


@dataclass
class TacticalPool:
    """戦術初期化プール。JSON で追加可能。"""

    entries: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls, path: str) -> "TacticalPool":
        if not os.path.isfile(path):
            return cls(_default_entries())
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(list(payload.get("entries", _default_entries())))

    def sample(self, rng=None) -> dict:
        rng = rng or np.random.default_rng()
        if not self.entries:
            return {"name": "default", "pose_bias": [0.0] * 6, "aggressiveness": 0.0}
        return dict(self.entries[int(rng.integers(0, len(self.entries)))])

    def add(self, entry: dict) -> None:
        self.entries.append(dict(entry))

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"entries": self.entries}, handle, ensure_ascii=False, indent=2)


def _default_entries() -> list[dict]:
    return [
        {"name": "formation", "pose_bias": [0.0, 2000.0, 0.0, 0.0, 0.0, 0.0], "aggressiveness": 0.3},
        {"name": "decoy", "pose_bias": [4000.0, 0.0, 0.0, 0.0, 0.0, 0.0], "aggressiveness": -0.2},
        {"name": "crank", "pose_bias": [0.0, 0.0, 0.0, 50.0, 0.0, 0.0], "aggressiveness": 0.5},
    ]


def propose_physical_candidates(
    mean_raw: np.ndarray,
    n: int = 8,
    noise: float = 0.15,
    pool: TacticalPool | None = None,
    rng=None,
) -> np.ndarray:
    """平均マクロ出力から物理成分だけ摂動した候補 (n, MACRO_OUTPUT_DIM)。"""
    rng = rng or np.random.default_rng()
    base = np.asarray(mean_raw, dtype=np.float64).reshape(MACRO_OUTPUT_DIM).copy()
    candidates = []
    for index in range(n):
        item = base.copy()
        item[:PHYSICAL_DIM] = np.clip(
            item[:PHYSICAL_DIM] + rng.normal(0.0, noise, size=PHYSICAL_DIM),
            -1.0,
            1.0,
        )
        if pool is not None and rng.random() < 0.4:
            entry = pool.sample(rng)
            bias = np.asarray(entry.get("pose_bias", [0.0] * 6), dtype=np.float64)[:6]
            # pose はデコード後空間に近いが、ここでは raw の先頭 6 に小さなバイアスを足す
            item[:6] = np.clip(item[:6] + bias / 20000.0, -1.0, 1.0)
            if "aggressiveness" in entry:
                item[14] = float(np.clip(entry["aggressiveness"], -1.0, 1.0))
        candidates.append(item)
    return np.stack(candidates)


def score_candidates_with_critic(
    candidates: np.ndarray,
    critic_net,
    feature_template: np.ndarray,
) -> np.ndarray:
    """候補ごとに critic 入力を作りスコア。生ネットの直接サンプリングは禁止、候補は物理摂動のみ。"""
    need = critic_net.in_dim
    scores = []
    template = np.asarray(feature_template, dtype=np.float64).reshape(-1)
    if template.size < need:
        padded = np.zeros(need, dtype=np.float64)
        padded[: template.size] = template
        template = padded
    else:
        template = template[:need]
    with torch.no_grad():
        for candidate in candidates:
            feat = template.copy()
            # 物理成分を特徴末尾に埋め込み、候補差を critic に見せる
            embed = min(PHYSICAL_DIM, need)
            feat[-embed:] = candidate[:embed]
            scores.append(float(critic_net(as_tensor(feat)).item()))
    return np.asarray(scores, dtype=np.float64)


def select_vge_action(
    mean_raw: np.ndarray,
    critic_net,
    feature_template: np.ndarray,
    *,
    n: int = 8,
    use_vge_prob: float = 0.4,
    pool: TacticalPool | None = None,
    rng=None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    if rng.random() >= use_vge_prob:
        return np.asarray(mean_raw, dtype=np.float64).reshape(MACRO_OUTPUT_DIM)
    candidates = propose_physical_candidates(mean_raw, n=n, pool=pool, rng=rng)
    scores = score_candidates_with_critic(candidates, critic_net, feature_template)
    return candidates[int(np.argmax(scores))]
