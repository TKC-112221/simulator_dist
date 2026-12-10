"""Virtual Goal Evaluation。command の物理成分だけを候補化し、予測→critic で選ぶ。"""

from __future__ import annotations

import numpy as np
import torch

from Agents.MyAgent.agent import MACRO_OUTPUT_DIM
from Agents.MyAgent.training.rl_policy import as_tensor
from Agents.MyAgent.training.tactical_init import TacticalPool


# pose(6) + target_enemy(8) が物理成分。aggressiveness 以降は触らない。
PHYSICAL_DIM = 14


def propose_physical_candidates(
    mean_raw: np.ndarray,
    n: int = 8,
    noise: float = 0.15,
    pool: TacticalPool | None = None,
    rng=None,
) -> np.ndarray:
    """平均マクロ出力から物理成分だけを変えた候補。通信成分は平均のまま。

    ノイズに加え、現在維持・一様ランダム・急旋回を必ず入れる。
    """
    rng = rng or np.random.default_rng()
    base = np.asarray(mean_raw, dtype=np.float64).reshape(MACRO_OUTPUT_DIM).copy()
    candidates = [base.copy()]
    hold = base.copy()
    candidates.append(hold)
    hard = base.copy()
    hard[:3] = np.clip(-base[:3], -1.0, 1.0)
    if float(np.max(np.abs(hard[:3]))) < 1e-6:
        hard[0] = 1.0
    candidates.append(hard)
    uniform = base.copy()
    uniform[:PHYSICAL_DIM] = rng.uniform(-1.0, 1.0, size=PHYSICAL_DIM)
    candidates.append(uniform)
    for _index in range(max(int(n), 1)):
        item = base.copy()
        item[:PHYSICAL_DIM] = np.clip(
            item[:PHYSICAL_DIM] + rng.normal(0.0, noise, size=PHYSICAL_DIM),
            -1.0,
            1.0,
        )
        if pool is not None and rng.random() < 0.4:
            entry = pool.sample(rng)
            bias = np.asarray(entry.get("pose_bias", [0.0] * 6), dtype=np.float64)[:6]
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


def score_candidates_with_future(candidates: np.ndarray, critic_net, feature_fn) -> np.ndarray:
    """候補ごとの 1 秒後特徴を feature_fn が作り、クリティックがその状態を採点する。"""
    scores = []
    with torch.no_grad():
        for candidate in candidates:
            feat = np.asarray(feature_fn(candidate), dtype=np.float64).reshape(-1)
            need = int(getattr(critic_net, "in_dim", feat.size))
            if feat.size < need:
                padded = np.zeros(need, dtype=np.float64)
                padded[: feat.size] = feat
                feat = padded
            else:
                feat = feat[:need]
            scores.append(float(critic_net(as_tensor(feat)).reshape(-1)[0].item()))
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
    feature_fn=None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    if rng.random() >= use_vge_prob:
        return np.asarray(mean_raw, dtype=np.float64).reshape(MACRO_OUTPUT_DIM)
    candidates = propose_physical_candidates(mean_raw, n=n, pool=pool, rng=rng)
    if feature_fn is None:
        scores = score_candidates_with_critic(candidates, critic_net, feature_template)
    else:
        scores = score_candidates_with_future(candidates, critic_net, feature_fn)
    return candidates[int(np.argmax(scores))]
