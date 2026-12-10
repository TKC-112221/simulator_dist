"""Hindsight 拡張・チャンク損失・PER 風サンプリング。

Phase 6 は軌跡の水平回転と鏡映を、姿勢だけでなく特徴・行動ラベルにもかける。
方位は北を x、東を y とした絶対方位の sin（東成分）・cos（北成分）で入っている。
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from Agents.MyAgent.agent import (
    COMM_DIM,
    COMM_DIR_X,
    ENEMY_MISSILE_DIM,
    FENCE_DIM,
    FRIEND_MISSILE_DIM,
    LOCAL_DIM,
    MACRO_OUTPUT_DIM,
    MAX_ALLY_AIRCRAFT,
    MAX_ENEMY_AIRCRAFT,
    MAX_ENEMY_ESCORTS,
    MAX_ENEMY_MISSILES,
    MAX_FRIEND_MISSILES,
    MICRO_OUTPUT_DIM,
    NUM_WEAPONS,
    OWN_DIM,
    POSE_DIM,
    PREDICTION_ENTITY_DIM,
    TARGET_ENEMY_DIM,
    TRACK_DIM,
    danger_feature_dim,
    history_dim,
    micro_feature_dim,
    step_dim,
)
from Agents.MyAgent.training.recording import EpisodeRecord, StepRecord


_YAW = {
    "yaw90": math.pi / 2.0,
    "yaw180": math.pi,
    "yaw270": -math.pi / 2.0,
}
_MODES = ("yaw90", "yaw180", "mirror")


def rotate_yaw(vector: np.ndarray, yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    x, y, z = vector
    return np.array([c * x - s * y, s * x + c * y, z], dtype=np.float64)


def mirror_xy(vector: np.ndarray) -> np.ndarray:
    return np.array([-vector[0], vector[1], vector[2]], dtype=np.float64)


def _check_mode(mode: str) -> None:
    if mode not in _YAW and mode != "mirror":
        raise ValueError(mode)


def _map_xyz(vector: np.ndarray, mode: str) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    if vector.size != 3:
        return vector
    if mode == "mirror":
        return mirror_xy(vector)
    return rotate_yaw(vector, _YAW[mode])


def _map_bearing(sin_east: float, cos_north: float, mode: str) -> tuple[float, float]:
    if mode == "mirror":
        return float(sin_east), -float(cos_north)
    yaw = _YAW[mode]
    c, s = math.cos(yaw), math.sin(yaw)
    north, east = float(cos_north), float(sin_east)
    return s * north + c * east, c * north - s * east


def _apply_bearing(array: np.ndarray, index: int, mode: str) -> None:
    sin_east, cos_north = _map_bearing(float(array[index]), float(array[index + 1]), mode)
    array[index] = sin_east
    array[index + 1] = cos_north


def _track_span() -> int:
    return (
        OWN_DIM
        + TRACK_DIM * MAX_ALLY_AIRCRAFT
        + TRACK_DIM * MAX_ENEMY_AIRCRAFT
        + TRACK_DIM * MAX_ENEMY_ESCORTS
        + ENEMY_MISSILE_DIM * MAX_ENEMY_MISSILES
        + FRIEND_MISSILE_DIM * MAX_FRIEND_MISSILES
    )


def transform_encoded_step(step: np.ndarray, mode: str) -> np.ndarray:
    """encode_step の絶対方位と陣営前方だけを回す。距離・高度・スカラーはそのまま。"""
    _check_mode(mode)
    array = np.asarray(step, dtype=np.float64).reshape(-1)
    if array.size != step_dim() or _track_span() + 3 + FENCE_DIM != array.size:
        return array
    out = array.copy()
    _apply_bearing(out, 1, mode)
    cursor = OWN_DIM
    for count, width in (
        (MAX_ALLY_AIRCRAFT, TRACK_DIM),
        (MAX_ENEMY_AIRCRAFT, TRACK_DIM),
        (MAX_ENEMY_ESCORTS, TRACK_DIM),
        (MAX_ENEMY_MISSILES, ENEMY_MISSILE_DIM),
        (MAX_FRIEND_MISSILES, FRIEND_MISSILE_DIM),
    ):
        for _ in range(count):
            _apply_bearing(out, cursor + 1, mode)
            cursor += width
    out[cursor:cursor + 3] = _map_xyz(out[cursor:cursor + 3], mode)
    return out


def transform_history_feature(feature: np.ndarray, mode: str) -> np.ndarray:
    array = np.asarray(feature, dtype=np.float64).reshape(-1)
    width = step_dim()
    if array.size != history_dim():
        return array
    out = array.copy()
    out[:width] = transform_encoded_step(out[:width], mode)
    out[width:width * 2] = transform_encoded_step(out[width:width * 2], mode)
    return out


def transform_macro_feature(feature: np.ndarray, mode: str) -> np.ndarray:
    array = np.asarray(feature, dtype=np.float64).reshape(-1)
    width = history_dim()
    if array.size < width:
        return array
    out = array.copy()
    out[:width] = transform_history_feature(out[:width], mode)
    return out


def transform_micro_feature(feature: np.ndarray, mode: str) -> np.ndarray:
    """自機方位、目標への相対位置・速度、狙う方向を回す。境界マージンはスカラーのまま。"""
    array = np.asarray(feature, dtype=np.float64).reshape(-1)
    if array.size != micro_feature_dim():
        return array
    out = array.copy()
    _apply_bearing(out, 1, mode)
    cursor = OWN_DIM + FENCE_DIM + 1
    out[cursor:cursor + 3] = _map_xyz(out[cursor:cursor + 3], mode)
    out[cursor + 3:cursor + 6] = _map_xyz(out[cursor + 3:cursor + 6], mode)
    out[cursor + 6:cursor + 9] = _map_xyz(out[cursor + 6:cursor + 9], mode)
    return out


def transform_danger_feature(feature: np.ndarray, mode: str) -> np.ndarray:
    array = np.asarray(feature, dtype=np.float64).reshape(-1)
    if array.size != danger_feature_dim():
        return array
    out = array.copy()
    width = step_dim()
    out[:width] = transform_encoded_step(out[:width], mode)
    return out


def transform_local_rows(feature: np.ndarray, mode: str) -> np.ndarray:
    array = np.asarray(feature, dtype=np.float64).reshape(-1)
    if array.size == 0 or array.size % LOCAL_DIM != 0:
        return array
    out = array.copy()
    for start in range(0, out.size, LOCAL_DIM):
        _apply_bearing(out, start + 1, mode)
    return out


def transform_history_sequence(feature: np.ndarray, mode: str, step_width: int) -> np.ndarray:
    array = np.asarray(feature, dtype=np.float64).reshape(-1)
    width = int(step_width)
    if width != step_dim() or array.size == 0 or array.size % width != 0:
        return array
    out = array.copy()
    for start in range(0, out.size, width):
        out[start:start + width] = transform_encoded_step(out[start:start + width], mode)
    return out


def transform_macro_action(action: np.ndarray, mode: str) -> np.ndarray:
    array = np.asarray(action, dtype=np.float64).reshape(-1)
    if array.size != MACRO_OUTPUT_DIM:
        return array
    out = array.copy()
    out[0:3] = _map_xyz(out[0:3], mode)
    out[3:6] = _map_xyz(out[3:6], mode)
    out[POSE_DIM:POSE_DIM + 3] = _map_xyz(out[POSE_DIM:POSE_DIM + 3], mode)
    comm = POSE_DIM + TARGET_ENEMY_DIM + 1 + NUM_WEAPONS
    out[comm + COMM_DIR_X:comm + COMM_DIR_X + 3] = _map_xyz(out[comm + COMM_DIR_X:comm + COMM_DIR_X + 3], mode)
    return out


def transform_micro_action(action: np.ndarray, mode: str) -> np.ndarray:
    array = np.asarray(action, dtype=np.float64).reshape(-1)
    if array.size != MICRO_OUTPUT_DIM:
        return array
    out = array.copy()
    if mode == "mirror":
        out[1] *= -1.0
        out[2] *= -1.0
    out[4:7] = _map_xyz(out[4:7], mode)
    return out


def transform_comm_rows(values: np.ndarray, mode: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0 or array.size % COMM_DIM != 0:
        return array
    out = array.copy()
    for start in range(0, out.size, COMM_DIM):
        out[start + COMM_DIR_X:start + COMM_DIR_X + 3] = _map_xyz(
            out[start + COMM_DIR_X:start + COMM_DIR_X + 3], mode
        )
    return out


def transform_prediction_rows(values: np.ndarray, mode: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0 or array.size % PREDICTION_ENTITY_DIM != 0:
        return array
    out = array.copy()
    for start in range(0, out.size, PREDICTION_ENTITY_DIM):
        out[start:start + 3] = _map_xyz(out[start:start + 3], mode)
        out[start + 3:start + 6] = _map_xyz(out[start + 3:start + 6], mode)
    return out


def _tolist(array: np.ndarray) -> list[float]:
    return np.asarray(array, dtype=np.float64).reshape(-1).tolist()


def _transform_feature_map(features: dict, mode: str) -> dict:
    out = dict(features)
    if "history" in out:
        out["history"] = _tolist(transform_history_feature(out["history"], mode))
    if "macro" in out:
        out["macro"] = _tolist(transform_macro_feature(out["macro"], mode))
    if "micro" in out:
        out["micro"] = _tolist(transform_micro_feature(out["micro"], mode))
    if "danger" in out:
        out["danger"] = _tolist(transform_danger_feature(out["danger"], mode))
    if "local" in out:
        out["local"] = _tolist(transform_local_rows(out["local"], mode))
    if "entity_tokens" in out:
        out["entity_tokens"] = _tolist(transform_local_rows(out["entity_tokens"], mode))
    if "macro_comms" in out:
        out["macro_comms"] = _tolist(transform_comm_rows(out["macro_comms"], mode))
    if "history_seq" in out:
        width = step_dim()
        if "step_width" in out:
            width = int(np.asarray(out["step_width"]).reshape(-1)[0])
        out["history_seq"] = _tolist(transform_history_sequence(out["history_seq"], mode, width))
    return out


def _transform_teacher(teacher: dict, mode: str) -> dict:
    out = dict(teacher)
    for key in ("prediction", "next_state"):
        if key in out:
            out[key] = _tolist(transform_prediction_rows(out[key], mode))
    if "macro" in out:
        out["macro"] = _tolist(transform_macro_action(out["macro"], mode))
    if "micro" in out:
        out["micro"] = _tolist(transform_micro_action(out["micro"], mode))
    return out


def _transform_step(step: StepRecord, mode: str) -> None:
    if len(step.command_pose) == 6:
        pose = np.asarray(step.command_pose, dtype=np.float64).copy()
        pose[:3] = _map_xyz(pose[:3], mode)
        pose[3:6] = _map_xyz(pose[3:6], mode)
        step.command_pose = pose.tolist()
    if len(step.command_enemy) >= 3:
        enemy = np.asarray(step.command_enemy, dtype=np.float64).copy()
        enemy[:3] = _map_xyz(enemy[:3], mode)
        step.command_enemy = enemy.tolist()
    if len(step.action_direction) == 3:
        step.action_direction = _map_xyz(np.asarray(step.action_direction, dtype=np.float64), mode).tolist()
    if mode == "mirror" and len(step.action_attitude) >= 3:
        attitude = [float(value) for value in step.action_attitude]
        attitude[1] *= -1.0
        attitude[2] *= -1.0
        step.action_attitude = attitude
    if len(step.communication) == COMM_DIM:
        step.communication = _tolist(transform_comm_rows(step.communication, mode))
    if step.features:
        step.features = _transform_feature_map(step.features, mode)
    if step.teacher:
        step.teacher = _transform_teacher(step.teacher, mode)
    events = dict(step.events or {})
    if "action_raw" in events:
        raw = np.asarray(events["action_raw"], dtype=np.float64).reshape(-1)
        if raw.size == MACRO_OUTPUT_DIM:
            events["action_raw"] = _tolist(transform_macro_action(raw, mode))
        elif raw.size == MICRO_OUTPUT_DIM:
            events["action_raw"] = _tolist(transform_micro_action(raw, mode))
    events["hindsight_augmented"] = 1.0
    step.events = events


def augment_episode(episode: EpisodeRecord, mode: str = "yaw90") -> EpisodeRecord:
    """水平回転または鏡映で軌道を増やす。特徴と行動ラベルも同じ変換に揃える。"""
    _check_mode(mode)
    clone = EpisodeRecord(
        episode_id=f"{episode.episode_id}-{mode}",
        phase=episode.phase,
        policy_version=episode.policy_version,
        source=episode.source,
        meta={**episode.meta, "hindsight": mode},
    )
    for step in episode.steps:
        item = copy.deepcopy(step)
        _transform_step(item, mode)
        clone.append(item)
    return clone


def expand_with_hindsight(
    episodes: list[EpisodeRecord],
    modes: tuple[str, ...] = _MODES,
) -> list[EpisodeRecord]:
    out = list(episodes)
    for episode in episodes:
        if (episode.meta or {}).get("hindsight"):
            continue
        for mode in modes:
            out.append(augment_episode(episode, mode))
    return out


def prepare_phase6_batch(episodes: list[EpisodeRecord]) -> list[EpisodeRecord]:
    """反転・回転を学習バッチへ足す。ルールはクリティックのみ、自己対戦はアクターも更新する。"""
    expanded = expand_with_hindsight(episodes)
    for episode in expanded:
        actor = 0.0 if episode.source == "rule" else 1.0
        meta_tactic = str((episode.meta or {}).get("viewpoint") or "") == "tactic"
        for step in episode.steps:
            events = dict(step.events or {})
            tactic = meta_tactic or str(events.get("viewpoint") or "") == "tactic"
            events["trajectory_id"] = episode.episode_id
            # ルールとドクトリンは異種方策。行動は写さず、クリティックだけが後段で使う。
            events["train_actor"] = 0.0 if tactic else actor
            if tactic:
                events["viewpoint"] = "tactic"
            events.pop("imitate_macro", None)
            step.events = events
    return expanded


@dataclass
class PERState:
    """簡易優先度。TD 誤差の絶対値を保持。"""

    priorities: dict[str, float]
    alpha: float = 0.6
    beta: float = 0.5
    eps: float = 1e-3

    def update(self, episode_id: str, td_error: float, *, offpolicy: bool = False) -> None:
        error = float(td_error)
        # オフポリシーは目標を上回った分だけ優先する。オンポリシーは TD の絶対値。
        magnitude = max(0.0, error) if offpolicy else abs(error)
        self.priorities[episode_id] = magnitude + self.eps

    def resample(self, ids: list[str], rng=None) -> tuple[list[int], np.ndarray]:
        """優先度に従って同じ件数を引き直す。優先度が揃っているときはそのまま。"""
        rng = rng or np.random.default_rng()
        if not ids:
            return [], np.zeros(0, dtype=np.float32)
        raw = np.asarray([self.priorities.get(item, 1.0) for item in ids], dtype=np.float64)
        if float(raw.max()) <= float(raw.min()) * 1.01:
            return list(range(len(ids))), np.ones(len(ids), dtype=np.float32)
        probs = raw ** self.alpha
        probs = probs / max(float(probs.sum()), 1e-12)
        chosen = rng.choice(len(ids), size=len(ids), replace=True, p=probs)
        weights = (len(ids) * probs[chosen]) ** (-self.beta)
        weights = weights / max(float(weights.max()), 1e-12)
        return chosen.tolist(), weights.astype(np.float32)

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


def best_chunk_targets(
    rewards,
    values,
    gamma: float = 0.99,
    windows: tuple[int, ...] = (3, 5, 10),
    include_remainder: bool = False,
) -> np.ndarray:
    """各時刻で、短い窓の N-step 収益のうち最も高いものを返す。

    既定は窓 3/5/10 のみ。長い試合の残り全体を混ぜると疎な終端勝敗に
    序盤が引っ張られやすいので、include_remainder=True のときだけ残りも候補にする。
    窓が終端に届いたときの次状態価値は 0。届かないときは values[t+N] を使う。
    """
    rewards = np.asarray(rewards, dtype=np.float64).reshape(-1)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    length = int(rewards.size)
    targets = np.zeros(length, dtype=np.float64)
    for start in range(length):
        best = -np.inf
        candidates = list(windows)
        if include_remainder:
            candidates.append(length - start)
        for window in candidates:
            span = min(int(window), length - start)
            if span <= 0:
                continue
            discounted = 0.0
            for offset in range(span):
                discounted += (gamma ** offset) * float(rewards[start + offset])
            end = start + span
            if end < length:
                discounted += (gamma ** span) * float(values[end])
            best = max(best, discounted)
        targets[start] = 0.0 if best == -np.inf else best
    return targets


def asymmetric_chunk_loss(values, targets) -> float:
    """V_target が現在の価値より高いときだけ二乗する。低いチャンクは 0。"""
    import torch

    values_t = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
    targets_t = torch.as_tensor(targets, dtype=torch.float32).reshape(-1)
    if int(values_t.numel()) == 0:
        return 0.0
    gap = torch.relu(targets_t - values_t)
    return float(torch.mean(gap ** 2).item())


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
