"""1 秒後の実測と、被弾・試合スコアを学習ラベルにする。"""

from __future__ import annotations

import numpy as np

from Agents.MyAgent.agent import (
    AIR_SPEED_DECODE,
    MISSILE_SPEED_DECODE,
    PREDICTION_ENTITY_DIM,
    PREDICTION_OFFSET_SCALE,
    _prediction_placeholders,
    norm,
)
from Agents.MyAgent.training.rewards import death_penalty


LETHAL_RADIUS_M = 30.0


def encode_observed_future(current, nxt) -> np.ndarray:
    """今のエンティティ順で、次観測の位置・速度を予測ヘッドと同じ尺度にする。

    最後の成分は在席。見えているとき 1、消えたとき -1。確信度の教師は損失側で誤差から作る。
    """
    future = {
        entity_id: (position, velocity)
        for _kind, entity_id, position, velocity in _prediction_placeholders(nxt)
    }
    origin = np.asarray(current.ownship.position, dtype=np.float64)
    rows = []
    for kind, entity_id, position, velocity in _prediction_placeholders(current):
        speed_scale = MISSILE_SPEED_DECODE if "missile" in kind else AIR_SPEED_DECODE
        if entity_id in future:
            position, velocity = future[entity_id]
            present = 1.0
        else:
            present = -1.0
        offset = (np.asarray(position, dtype=np.float64) - origin) / PREDICTION_OFFSET_SCALE
        scaled_velocity = np.asarray(velocity, dtype=np.float64) / speed_scale
        rows.append(np.concatenate([
            np.clip(offset, -1.0, 1.0),
            np.clip(scaled_velocity, -1.0, 1.0),
            [present],
        ]))
    if not rows:
        return np.zeros((0, PREDICTION_ENTITY_DIM), dtype=np.float64)
    return np.stack(rows)


def was_hit(observation) -> bool:
    if not observation.ownship.alive:
        return True
    own = observation.ownship.position
    for missile in observation.enemy_missiles:
        if missile.range_known and norm(missile.position - own) <= LETHAL_RADIUS_M:
            return True
    return False


def missile_danger_label(observation) -> float:
    """着弾そのものより手前の、接近する敵誘導弾の危険度。0 は脅威なし。"""
    if was_hit(observation):
        return 1.0
    own = observation.ownship.position
    own_velocity = observation.ownship.velocity
    best = 0.0
    for missile in observation.enemy_missiles:
        if not missile.range_known:
            continue
        relative = np.asarray(missile.position, dtype=np.float64) - np.asarray(own, dtype=np.float64)
        distance = float(norm(relative))
        if distance < 1.0:
            return 1.0
        closing = -float(np.dot(relative / distance, np.asarray(missile.velocity, dtype=np.float64) - np.asarray(own_velocity, dtype=np.float64)))
        if closing <= 1.0:
            score = max(0.0, 1.0 - distance / 40000.0) * 0.3
        else:
            time_to_go = distance / closing
            score = float(np.clip((40.0 - time_to_go) / 40.0, 0.0, 1.0))
        best = max(best, score)
    return best


def attach_future(record, current, nxt, *, add_death_reward: bool = False) -> None:
    """前ステップへ、実測の 1 秒後と被弾ラベルを書く。"""
    target = encode_observed_future(current, nxt)
    teacher = dict(record.teacher or {})
    teacher["next_state"] = target.reshape(-1).tolist()
    record.teacher = teacher
    events = dict(record.events or {})
    measured = missile_danger_label(nxt)
    existing = events.get("danger_label")
    # 誘導弾が無い短い見本の代理ラベルは残す。接近弾があるときだけ実測で上書きする。
    if measured > 0.0:
        events["danger_label"] = measured
    elif existing is None:
        events["danger_label"] = 0.0
    hit = measured >= 1.0
    if hit and add_death_reward and not events.get("died"):
        events["died"] = True
        events["reward"] = float(events.get("reward", 0.0)) + death_penalty(
            float(record.aggressiveness), 1.0, 1.0
        )
    record.events = events


def mark_dead(record) -> None:
    """次観測を得られず撃墜されたステップ。"""
    events = dict(record.events or {})
    if events.get("died"):
        record.events = events
        return
    events["died"] = True
    events["done"] = True
    events["danger_label"] = 1.0
    events["reward"] = float(events.get("reward", 0.0)) + death_penalty(
        float(record.aggressiveness), 1.0, 1.0
    )
    record.events = events


def terminal_team_reward(meta: dict | None, team: str) -> float:
    meta = meta or {}
    scores = meta.get("scores")
    if isinstance(scores, dict) and team in scores:
        try:
            return float(scores[team])
        except (TypeError, ValueError):
            pass
    winner = str(meta.get("winner") or "")
    if winner == team:
        return 1.0
    if winner in {"Red", "Blue"}:
        return -1.0
    return 0.0


def stamp_terminal(episode) -> None:
    """各機の最終ステップに、その陣営の試合スコアを足す。"""
    if not episode.steps:
        return
    last = {}
    for step in episode.steps:
        last[step.own_id] = step
    for step in last.values():
        events = dict(step.events or {})
        events["done"] = True
        events["team_reward"] = float(events.get("team_reward", 0.0)) + terminal_team_reward(
            episode.meta, step.team
        )
        step.events = events
