"""対戦・学習エピソードの記録。

decision_trace は軽量な挙動確認用。ここに置く軌跡バッファは BC / RL 用の本記録。
metrics.jsonl はラン単位のスカラー監視用。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from Agents.MyAgent.agent import (
    PipelineStep,
    encode_danger_target,
    encode_macro_target,
    encode_micro_target,
    encode_prediction_target,
)


@dataclass
class StepRecord:
    """1 機・1 ステップ。学習に必要な中間出力と、任意のルール教師を持つ。"""

    time: float
    dt: float
    own_id: str
    team: str
    history_len: int
    weapon_team_remaining: int
    weapon_ratio: list[float]
    threat_index: float
    danger_index: float
    danger_batch: list[float]
    aggressiveness: float
    command_pose: list[float]
    command_enemy: list[float]
    weapon_permit: list[float]
    communication: list[float]
    action_attitude: list[float]
    action_direction: list[float]
    action_speed: float
    launch: bool
    feedback_danger: float
    feedback_weapon: list[float]
    feedback_energy: float
    prediction_mean_confidence: float
    prediction_enemy_energy: float
    prediction_missile_energy: float
    events: dict[str, Any] = field(default_factory=dict)
    teacher: dict[str, Any] | None = None
    features: dict[str, list[float]] | None = None


@dataclass
class EpisodeRecord:
    episode_id: str
    phase: str
    policy_version: str
    source: str
    steps: list[StepRecord] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def append(self, step: StepRecord) -> None:
        self.steps.append(step)


class TrajectoryBuffer:
    """メモリ上のエピソード列。必要なら jsonl / npz に落とす。"""

    def __init__(self, keep_last: int = 256):
        self.keep_last = int(keep_last)
        self.episodes: list[EpisodeRecord] = []

    def start_episode(
        self,
        episode_id: str,
        phase: str,
        policy_version: str = "untrained",
        source: str = "rule",
        **meta,
    ) -> EpisodeRecord:
        episode = EpisodeRecord(
            episode_id=str(episode_id),
            phase=str(phase),
            policy_version=str(policy_version),
            source=str(source),
            meta=dict(meta),
        )
        self.episodes.append(episode)
        if len(self.episodes) > self.keep_last:
            self.episodes = self.episodes[-self.keep_last :]
        return episode

    def add_pipeline_step(
        self,
        episode: EpisodeRecord,
        step: PipelineStep,
        *,
        teacher: PipelineStep | None = None,
        events: dict | None = None,
        features: dict[str, np.ndarray] | None = None,
    ) -> StepRecord:
        record = serialize_pipeline_step(step, teacher=teacher, events=events, features=features)
        episode.append(record)
        return record

    def extend(self, other: "TrajectoryBuffer") -> None:
        self.episodes.extend(other.episodes)
        if len(self.episodes) > self.keep_last:
            self.episodes = self.episodes[-self.keep_last :]

    def all_steps(self, phase: str | None = None, source: str | None = None) -> list[StepRecord]:
        rows = []
        for episode in self.episodes:
            if phase is not None and episode.phase != phase:
                continue
            if source is not None and episode.source != source:
                continue
            rows.extend(episode.steps)
        return rows

    def save_jsonl(self, path: str) -> None:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            for episode in self.episodes:
                handle.write(json.dumps(_to_jsonable(asdict(episode)), ensure_ascii=False) + "\n")

    @classmethod
    def load_jsonl(cls, path: str, keep_last: int = 256) -> "TrajectoryBuffer":
        buffer = cls(keep_last=keep_last)
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                episode = EpisodeRecord(
                    episode_id=payload["episode_id"],
                    phase=payload["phase"],
                    policy_version=payload.get("policy_version", ""),
                    source=payload.get("source", ""),
                    meta=payload.get("meta", {}),
                )
                for step in payload.get("steps", []):
                    episode.steps.append(StepRecord(**step))
                buffer.episodes.append(episode)
        if len(buffer.episodes) > buffer.keep_last:
            buffer.episodes = buffer.episodes[-buffer.keep_last :]
        return buffer


class MetricsLogger:
    """学習ランのスカラー指標。1 行 1 イベントの jsonl。"""

    def __init__(self, path: str):
        self.path = path
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    def log(self, phase: str, step: int, **metrics) -> None:
        record = {
            "ts": time.time(),
            "phase": phase,
            "step": int(step),
            **{key: _metric_value(value) for key, value in metrics.items()},
        }
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()


def serialize_pipeline_step(
    step: PipelineStep,
    *,
    teacher: PipelineStep | None = None,
    events: dict | None = None,
    features: dict[str, np.ndarray] | None = None,
) -> StepRecord:
    observation = step.history.latest
    teacher_blob = None
    if teacher is not None:
        teacher_blob = {
            "prediction": encode_prediction_target(
                teacher.prediction, observation.ownship.position
            ).reshape(-1).tolist(),
            "danger": encode_danger_target(teacher.danger).tolist(),
            "macro": encode_macro_target(teacher.macro, observation.ownship.position).tolist(),
            "micro": encode_micro_target(teacher.action).tolist(),
            "threat_index": float(teacher.threat.threat_index),
            "aggressiveness": float(teacher.macro.command.aggressiveness_scalar),
        }
    feature_blob = None
    if features:
        feature_blob = {key: np.asarray(value, dtype=np.float64).reshape(-1).tolist() for key, value in features.items()}
    return StepRecord(
        time=float(observation.time),
        dt=float(observation.dt),
        own_id=observation.ownship.entity_id,
        team=observation.ownship.team,
        history_len=len(step.history.steps),
        weapon_team_remaining=int(step.weapon_count.team_remaining),
        weapon_ratio=[float(value) for value in step.weapon_count.ratio],
        threat_index=float(step.threat.threat_index),
        danger_index=float(step.danger.danger_index),
        danger_batch=[float(item.danger_index) for item in step.danger_batch],
        aggressiveness=float(step.macro.command.aggressiveness_scalar),
        command_pose=step.macro.command.target_pose.tolist(),
        command_enemy=step.macro.command.target_enemy.tolist(),
        weapon_permit=step.macro.command.weapon_permit.tolist(),
        communication=step.macro.communication.values.tolist(),
        action_attitude=[step.action.pitch, step.action.yaw, step.action.roll, step.action.accel],
        action_direction=step.action.desired_direction.tolist(),
        action_speed=float(step.action.desired_speed),
        launch=bool(step.action.launch),
        feedback_danger=float(step.feedback_out.danger_index),
        feedback_weapon=step.feedback_out.weapon_state.tolist(),
        feedback_energy=float(step.feedback_out.energy_state),
        prediction_mean_confidence=float(step.prediction.mean_confidence),
        prediction_enemy_energy=float(step.prediction.enemy_energy_total),
        prediction_missile_energy=float(step.prediction.enemy_missile_energy_total),
        events=dict(events or {}),
        teacher=teacher_blob,
        features=feature_blob,
    )


def split_episode_by_team(episode: EpisodeRecord, sides: dict[str, dict]) -> list[EpisodeRecord]:
    """1 試合に混ざった両陣営のステップを、陣営ごとのエピソードに分ける。

    sides はチーム名から source / policy_version / viewpoint / doctrine を引く。
    ルール側は戦術の見本、学習側は同じ試合での対処になる。
    """
    grouped: dict[str, list[StepRecord]] = {}
    for step in episode.steps:
        grouped.setdefault(str(step.team or ""), []).append(step)
    children = []
    for team, steps in grouped.items():
        spec = dict(sides.get(team, {}))
        meta = dict(episode.meta)
        meta.update(
            {
                "team": team,
                "viewpoint": str(spec.get("viewpoint", "")),
                "doctrine": str(spec.get("doctrine", "")),
                "opponent_doctrine": str(spec.get("opponent_doctrine", "")),
                "formation": str(spec.get("formation", meta.get("formation", ""))),
                "tactic": str(spec.get("tactic", meta.get("tactic", ""))),
                "aggression": spec.get("aggression", meta.get("aggression", "")),
            }
        )
        children.append(
            EpisodeRecord(
                episode_id=f"{episode.episode_id}-{team or 'unknown'}",
                phase=episode.phase,
                policy_version=str(spec.get("policy_version") or episode.policy_version or "rule-teacher"),
                source=str(spec.get("source") or episode.source),
                steps=list(steps),
                meta=meta,
            )
        )
    return children


def record_dual_step(
    buffer_episode: EpisodeRecord,
    learner_step: PipelineStep,
    teacher_step: PipelineStep,
    *,
    events: dict | None = None,
) -> StepRecord:
    """学習方策のステップと、同入力のルール教師を並べて残す。"""
    record = serialize_pipeline_step(learner_step, teacher=teacher_step, events=events)
    buffer_episode.append(record)
    return record


def summarize_episode(episode: EpisodeRecord) -> dict[str, float]:
    if not episode.steps:
        return {"steps": 0.0}
    launches = sum(1.0 for step in episode.steps if step.launch)
    dangers = [step.danger_index for step in episode.steps]
    return {
        "steps": float(len(episode.steps)),
        "launches": launches,
        "mean_danger": float(np.mean(dangers)),
        "max_threat": float(max(step.threat_index for step in episode.steps)),
        "final_aggressiveness": float(episode.steps[-1].aggressiveness),
    }


def _metric_value(value):
    if isinstance(value, (float, int, bool, str)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return float(value)


def _to_jsonable(value):
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
