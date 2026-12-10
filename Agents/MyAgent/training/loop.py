"""メイン学習ループ。

順序: BC ウォームアップ → P0 予測の教師あり継続 → P1 ミクロ服従の骨格。
相互依存は、各フェーズで更新対象以外を固定することで切る。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from Agents.MyAgent.agent import (
    CommandVector,
    DangerOutput,
    LearnedSubstitute,
    ObservationHistory,
    PredictedEntity,
    StatePrediction,
    ThreatOutput,
    build_learned_pipeline,
    build_rule_based_pipeline,
    decode_micro,
    encode_history,
    encode_micro_target,
    encode_prediction_target,
    micro_imitation_loss,
    entity_local,
    micro_features,
    parse_step,
    specific_energy,
)
from Agents.MyAgent.training.bc import BehaviorCloningTrainer, collect_bc_episode_with_features
from Agents.MyAgent.training.recording import MetricsLogger, TrajectoryBuffer, summarize_episode
from Agents.MyAgent.training.rewards import MicroRewardInputs, micro_reward


PHASES = (
    "bc",
    "p0_predictor",
    "p1_micro",
    "p2_micro",
    "p3_micro",
    "p4_micro",
    "p4b_danger",
    "p5_macro",
    "p6_hindsight",
    "p7",
)


@dataclass
class TrainConfig:
    run_dir: str = "Agents/MyAgent/training_runs/default"
    bc_epochs: int = 20
    bc_batch_size: int = 16
    p0_epochs: int = 10
    p1_epochs: int = 10
    lr: float = 1e-3
    keep_episodes: int = 128
    seed: int = 0


@dataclass
class TrainState:
    phase: str = "bc"
    global_step: int = 0
    buffer: TrajectoryBuffer = field(default_factory=lambda: TrajectoryBuffer(128))
    substitute: LearnedSubstitute = field(default_factory=LearnedSubstitute)


class TrainingLoop:
    """オフラインフレーム列で回せる学習ループ。実シミュ接続はあとから差し替える。"""

    def __init__(self, config: TrainConfig | None = None, substitute: LearnedSubstitute | None = None):
        self.config = config or TrainConfig()
        os.makedirs(self.config.run_dir, exist_ok=True)
        self.metrics = MetricsLogger(os.path.join(self.config.run_dir, "metrics.jsonl"))
        self.substitute = substitute or LearnedSubstitute()
        self.state = TrainState(buffer=TrajectoryBuffer(self.config.keep_episodes), substitute=self.substitute)
        self.bc = BehaviorCloningTrainer(self.substitute, lr=self.config.lr)
        self.rule = build_rule_based_pipeline()
        self.learner = build_learned_pipeline(substitute=self.substitute)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

    def run(self, frame_episodes: list[list[dict]], stop_after: str = "p1_micro") -> TrainState:
        """frame_episodes: 各要素が 1 エピソード分の観測 dict 列。"""
        self.state.phase = "bc"
        self._run_bc(frame_episodes)
        if stop_after == "bc":
            return self._finish()
        self.state.phase = "p0_predictor"
        self._run_p0(frame_episodes)
        if stop_after == "p0_predictor":
            return self._finish()
        self.state.phase = "p1_micro"
        self._run_p1(frame_episodes)
        return self._finish()

    def _finish(self) -> TrainState:
        path = os.path.join(self.config.run_dir, "trajectories.jsonl")
        self.state.buffer.save_jsonl(path)
        ckpt = os.path.join(self.config.run_dir, "checkpoint.pt")
        self.substitute.save(ckpt)
        self.metrics.log(self.state.phase, self.state.global_step, event="checkpoint", path=ckpt)
        return self.state

    def _run_bc(self, frame_episodes: list[list[dict]]) -> None:
        for index, frames in enumerate(frame_episodes):
            collect_bc_episode_with_features(
                self.bc, frames, self.state.buffer, episode_id=f"bc-{index}"
            )
        steps = self.state.buffer.all_steps(phase="bc")
        stats = self.bc.fit_steps(steps, epochs=self.config.bc_epochs, batch_size=self.config.bc_batch_size)
        self.state.global_step += 1
        self.metrics.log("bc", self.state.global_step, **stats, episodes=len(frame_episodes))

    def _run_p0(self, frame_episodes: list[list[dict]]) -> None:
        """次観測を教師にした予測の継続学習。マクロ・ミクロは更新しない。"""
        params = list(self.substitute.predictor.parameters())
        optim = torch.optim.Adam(params, lr=self.config.lr)
        losses = []
        for _ in range(self.config.p0_epochs):
            for frames in frame_episodes:
                if len(frames) < 2:
                    continue
                for index in range(len(frames) - 1):
                    history = ObservationHistory(tuple(parse_step(frame) for frame in frames[max(0, index - 7):index + 1]))
                    actual = parse_step(frames[index + 1])
                    teacher_pred = self.rule.predictor.predict(history)
                    # 教師はルール予測でも次観測でもよい。ここでは次観測の運動をターゲットにする。
                    target_entities = []
                    target_entities.append(
                        PredictedEntity(
                            actual.ownship.entity_id,
                            "ownship",
                            actual.ownship.position,
                            actual.ownship.velocity,
                            1.0,
                            specific_energy(actual.ownship.position, actual.ownship.velocity, actual.ownship.altitude),
                        )
                    )
                    for enemy in actual.enemies:
                        target_entities.append(
                            PredictedEntity(enemy.entity_id, "enemy", enemy.position, enemy.velocity, 1.0, 0.0)
                        )
                    target = StatePrediction(1.0, tuple(target_entities), 0.0, 0.0, 1.0)
                    placeholders = []
                    latest = history.latest
                    placeholders.append(("ownship", latest.ownship.entity_id, latest.ownship.position, latest.ownship.velocity))
                    for enemy in latest.enemies:
                        placeholders.append(("enemy", enemy.entity_id, enemy.position, enemy.velocity))
                    if not placeholders:
                        continue
                    local = np.stack([
                        entity_local(kind, pos, vel, latest.ownship) for kind, _i, pos, vel in placeholders
                    ])
                    # ターゲットをプレースホルダ順に揃える
                    by_id = {entity.entity_id: entity for entity in target.entities}
                    ordered = []
                    for kind, entity_id, pos, vel in placeholders:
                        entity = by_id.get(entity_id)
                        if entity is None:
                            entity = PredictedEntity(entity_id, kind, pos, vel, 0.35, 0.0)
                        ordered.append(entity)
                    target_ordered = StatePrediction(1.0, tuple(ordered), 0.0, 0.0, 1.0)
                    pred = self.substitute.predictor.net(
                        torch.as_tensor(encode_history(history), dtype=torch.float32),
                        torch.as_tensor(local, dtype=torch.float32),
                    )
                    target_raw = torch.as_tensor(
                        encode_prediction_target(target_ordered, latest.ownship.position),
                        dtype=torch.float32,
                    )
                    loss = torch.mean((pred - target_raw) ** 2)
                    optim.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 1.0)
                    optim.step()
                    losses.append(float(loss.item()))
                    del teacher_pred
        self.state.global_step += 1
        self.metrics.log(
            "p0_predictor",
            self.state.global_step,
            pred_loss=float(np.mean(losses) if losses else 0.0),
            samples=float(len(losses)),
        )

    def _run_p1(self, frame_episodes: list[list[dict]]) -> None:
        """マクロを呼ばず、スクリプト command への服従を学習する骨格。"""
        params = list(self.substitute.micro.parameters())
        # 予測・危険度・マクロは固定
        for component in (self.substitute.predictor, self.substitute.danger_model, self.substitute.macro):
            for tensor in component.parameters():
                tensor.requires_grad_(False)
        optim = torch.optim.Adam(params, lr=self.config.lr)
        rewards = []
        losses = []
        for epoch in range(self.config.p1_epochs):
            for ep_index, frames in enumerate(frame_episodes):
                episode = self.state.buffer.start_episode(
                    f"p1-{epoch}-{ep_index}", phase="p1_micro", source="scripted", policy_version="learner"
                )
                history_steps = []
                self.learner.reset()
                for frame in frames:
                    history_steps.append(parse_step(frame))
                    history = ObservationHistory(tuple(history_steps[-8:]))
                    observation = history.latest
                    command = scripted_approach_command(observation)
                    prediction = self.substitute.predictor.predict(history)
                    threat = ThreatOutput(0.0, (), 0.0)
                    danger = DangerOutput(0.0, command.aggressiveness_scalar)
                    # 特徴経由でミクロを更新（決定的 MSE を服従誤差の代理にする）
                    features = micro_features(observation, prediction, danger, command)
                    raw = self.substitute.micro.net(torch.as_tensor(features, dtype=torch.float32))
                    action = decode_micro(raw.detach().cpu().numpy(), command.weapon_permit)
                    # 教師は「command に理想追従したルールミクロ」
                    teacher_action = self.rule.micro.act(observation, prediction, danger, command)
                    target = torch.as_tensor(encode_micro_target(teacher_action), dtype=torch.float32)
                    loss = micro_imitation_loss(raw, target)
                    optim.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 1.0)
                    optim.step()
                    losses.append(float(loss.item()))
                    offset = command.target_pose[:3] - observation.ownship.position
                    distance = float(np.linalg.norm(offset))
                    heading = float(np.arccos(np.clip(
                        np.dot(
                            observation.ownship.forward / max(np.linalg.norm(observation.ownship.forward), 1e-6),
                            offset / max(distance, 1e-6),
                        ),
                        -1.0,
                        1.0,
                    )))
                    speed_err = float(np.linalg.norm(command.target_pose[3:6]) - observation.ownship.speed)
                    reward = micro_reward(
                        1,
                        MicroRewardInputs(
                            distance_m=distance,
                            heading_error_rad=heading,
                            speed_error_mps=speed_err,
                            specific_energy=specific_energy(
                                observation.ownship.position,
                                observation.ownship.velocity,
                                observation.ownship.altitude,
                            ),
                            aggressiveness=1.0,
                        ),
                    )
                    rewards.append(reward["total"])
                    # 記録用にパイプライン相当を残す
                    from Agents.MyAgent.training.recording import StepRecord

                    episode.append(
                        StepRecord(
                            time=float(observation.time),
                            dt=float(observation.dt),
                            own_id=observation.ownship.entity_id,
                            team=observation.ownship.team,
                            history_len=len(history.steps),
                            weapon_team_remaining=0,
                            weapon_ratio=[],
                            threat_index=0.0,
                            danger_index=0.0,
                            danger_batch=[],
                            aggressiveness=1.0,
                            command_pose=command.target_pose.tolist(),
                            command_enemy=command.target_enemy.tolist(),
                            weapon_permit=command.weapon_permit.tolist(),
                            communication=[0.0] * 8,
                            action_attitude=[action.pitch, action.yaw, action.roll, action.accel],
                            action_direction=action.desired_direction.tolist(),
                            action_speed=float(action.desired_speed),
                            launch=bool(action.launch),
                            feedback_danger=0.0,
                            feedback_weapon=[0.0, 0.0, 0.0, 0.0],
                            feedback_energy=0.0,
                            prediction_mean_confidence=float(prediction.mean_confidence),
                            prediction_enemy_energy=float(prediction.enemy_energy_total),
                            prediction_missile_energy=float(prediction.enemy_missile_energy_total),
                            events={"reward": reward["total"]},
                        )
                    )
                self.metrics.log("p1_micro", self.state.global_step, **summarize_episode(episode))
        for component in (self.substitute.predictor, self.substitute.danger_model, self.substitute.macro):
            for tensor in component.parameters():
                tensor.requires_grad_(True)
        self.state.global_step += 1
        self.metrics.log(
            "p1_micro",
            self.state.global_step,
            micro_loss=float(np.mean(losses) if losses else 0.0),
            mean_reward=float(np.mean(rewards) if rewards else 0.0),
        )


def scripted_approach_command(observation) -> CommandVector:
    """Phase 1 用。敵がいればその方向、いなければ陣営前方へ。"""
    own = observation.ownship
    if observation.enemies:
        target = observation.enemies[0]
        offset = target.position - own.position
        direction = offset / max(float(np.linalg.norm(offset)), 1e-6)
        speed = 300.0
        pose = np.concatenate([own.position + direction * speed * 8.0, direction * speed])
        enemy = np.zeros(8, dtype=np.float64)
        enemy[:3] = direction
        enemy[3] = min(float(np.linalg.norm(offset)) / 1e5, 1.0)
        enemy[6] = 1.0
    else:
        direction = np.asarray(observation.team_forward, dtype=np.float64)
        direction = direction / max(float(np.linalg.norm(direction)), 1e-6)
        speed = 300.0
        pose = np.concatenate([own.position + direction * speed * 8.0, direction * speed])
        enemy = np.zeros(8, dtype=np.float64)
    return CommandVector(pose, enemy, 1.0, np.zeros(1, dtype=np.float64))
