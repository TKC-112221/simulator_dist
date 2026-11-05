"""訓練用ロールアウト。確率的ミクロ／マクロをサンプルし reward と log_prob を書く。"""

from __future__ import annotations

import numpy as np
import torch

from Agents.MyAgent.agent import (
    DangerOutput,
    MICRO_OUTPUT_DIM,
    ObservationHistory,
    build_learned_pipeline,
    decode_micro,
    micro_features,
    parse_step,
    specific_energy,
)
from Agents.MyAgent.training.envs.missile_evasion import evasion_command
from Agents.MyAgent.training.envs.scripted_micro import build_scripted_command
from Agents.MyAgent.training.recording import TrajectoryBuffer, serialize_pipeline_step
from Agents.MyAgent.training.rewards import MicroRewardInputs, micro_reward
from Agents.MyAgent.training.rl_policy import StochasticMicroPolicy, as_tensor


def _phase_number(phase: str) -> int:
    if phase.startswith("p1"):
        return 1
    if phase.startswith("p2"):
        return 2
    if phase.startswith("p3"):
        return 3
    if phase.startswith("p4") and "danger" not in phase:
        return 4
    return 4


def collect_micro_rl_episode(
    substitute,
    frames: list[dict],
    buffer: TrajectoryBuffer,
    episode_id: str,
    phase: str,
    policy: StochasticMicroPolicy | None = None,
    policy_version: str = "learner",
    source: str = "selfplay",
):
    """スクリプト command + 確率的ミクロで 1 エピソードを記録する。"""
    policy = policy or StochasticMicroPolicy(substitute.micro.net, MICRO_OUTPUT_DIM)
    learner = build_learned_pipeline(substitute=substitute)
    learner.reset()
    episode = buffer.start_episode(episode_id, phase=phase, source=source, policy_version=policy_version)
    history_steps = []
    for index, frame in enumerate(frames):
        history_steps.append(parse_step(frame))
        history = ObservationHistory(tuple(history_steps[-8:]))
        observation = history.latest
        if phase == "p3_micro" and (observation.enemy_missiles or index % 2 == 0):
            # 半分は回避コマンド
            if observation.enemy_missiles:
                command = evasion_command(observation)
            else:
                command = build_scripted_command(observation, phase=phase, step=index)
        else:
            command = build_scripted_command(observation, phase=phase, step=index)

        prediction = substitute.predictor.predict(history)
        danger = DangerOutput(0.0, command.aggressiveness_scalar)
        features = micro_features(observation, prediction, danger, command)
        # 確率的方策は平均ネットを呼ぶ。時系列は MicroNet 側で任意。
        with torch.enable_grad():
            sample = policy.act(as_tensor(features))
        action_raw = sample.action.detach().cpu().numpy()
        log_prob = float(sample.log_prob.detach().cpu().numpy().reshape(-1)[0])
        if hasattr(substitute, "micro") and hasattr(substitute.micro, "set_history"):
            substitute.micro.set_history(history)
        action = decode_micro(action_raw, command.weapon_permit)

        offset = command.target_pose[:3] - observation.ownship.position
        distance = float(np.linalg.norm(offset))
        forward = observation.ownship.forward / max(float(np.linalg.norm(observation.ownship.forward)), 1e-6)
        heading = float(np.arccos(np.clip(np.dot(forward, offset / max(distance, 1e-6)), -1.0, 1.0)))
        speed_err = float(np.linalg.norm(command.target_pose[3:6]) - observation.ownship.speed)
        reward = micro_reward(
            _phase_number(phase),
            MicroRewardInputs(
                distance_m=distance,
                heading_error_rad=heading,
                speed_error_mps=speed_err,
                specific_energy=specific_energy(
                    observation.ownship.position,
                    observation.ownship.velocity,
                    observation.ownship.altitude,
                ),
                aggressiveness=float(command.aggressiveness_scalar),
            ),
        )
        # パイプラインステップを一度通して記録形を揃える
        step = learner.step(history)
        # command / action は上書き記録
        record = serialize_pipeline_step(
            step,
            events={
                "reward": reward["total"],
                "reward_terms": reward,
                "log_prob": log_prob,
                "action_raw": action_raw.tolist(),
                "done": index == len(frames) - 1,
            },
            features={"micro": features},
        )
        record.aggressiveness = float(command.aggressiveness_scalar)
        record.command_pose = command.target_pose.tolist()
        record.command_enemy = command.target_enemy.tolist()
        record.weapon_permit = command.weapon_permit.tolist()
        record.action_attitude = [action.pitch, action.yaw, action.roll, action.accel]
        record.action_direction = action.desired_direction.tolist()
        record.action_speed = float(action.desired_speed)
        record.launch = bool(action.launch)
        episode.append(record)
    return episode


def annotate_bc_steps_with_dummy_rl(steps) -> None:
    """既存 BC ステップにダミー log_prob を足して PPO フォールバックを避ける試験用。"""
    for step in steps:
        events = dict(step.events or {})
        if "reward" not in events:
            events["reward"] = 0.0
        if "log_prob" not in events and step.features and "micro" in step.features:
            events["log_prob"] = 0.0
            teacher = (step.teacher or {}).get("micro")
            if teacher is not None:
                events["action_raw"] = list(teacher)
        step.events = events
