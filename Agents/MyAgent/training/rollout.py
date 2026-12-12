"""訓練用ロールアウト。確率的ミクロ／マクロをサンプルし reward と log_prob を書く。"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch

from Agents.MyAgent.agent import (
    MICRO_OUTPUT_DIM,
    ObservationHistory,
    build_learned_pipeline,
    decode_micro,
    micro_features,
    parse_step,
)
from Agents.MyAgent.training.bc import attach_bc_features
from Agents.MyAgent.training.envs.kinematic_step import step_kinematics
from Agents.MyAgent.training.envs.missile_evasion import evasion_command
from Agents.MyAgent.training.envs.scripted_micro import build_scripted_command
from Agents.MyAgent.training.outcomes import attach_future
from Agents.MyAgent.training.recording import TrajectoryBuffer, serialize_pipeline_step
from Agents.MyAgent.training.rewards import (
    MicroRewardInputs,
    action_follow_errors,
    follow_match_reward,
    micro_reward,
)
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
    """スクリプト command と確率的ミクロで、1 秒積分した軌道を記録する。"""
    policy = policy or StochasticMicroPolicy(substitute.micro.net, MICRO_OUTPUT_DIM)
    learner = build_learned_pipeline(substitute=substitute)
    learner.reset()
    episode = buffer.start_episode(episode_id, phase=phase, source=source, policy_version=policy_version)
    if not frames:
        return episode
    live = copy.deepcopy(frames[0])
    history_steps = []
    horizon = max(len(frames), 1)
    for index in range(horizon):
        history_steps.append(parse_step(live))
        history = ObservationHistory(tuple(history_steps[-8:]))
        observation = history.latest
        if phase == "p3_micro" and observation.enemy_missiles and index % 2 == 0:
            command = evasion_command(observation)
        else:
            command = build_scripted_command(observation, phase=phase, step=index)

        step = learner.step(history)
        features = attach_bc_features(history, step)
        micro_feat = micro_features(observation, step.prediction, step.danger, command)
        features["micro"] = micro_feat
        with torch.no_grad():
            sample = policy.act(as_tensor(micro_feat))
        action_raw = sample.action.detach().cpu().numpy()
        log_prob = float(sample.log_prob.detach().cpu().numpy().reshape(-1)[0])
        action = decode_micro(action_raw, command.weapon_permit)
        live, outcome = step_kinematics(live, action, dt=float(observation.dt or 1.0))
        offset = command.target_pose[:3] - observation.ownship.position
        distance = float(np.linalg.norm(offset))
        if command.has_target_pose:
            reference = command.target_pose[3:6]
        else:
            reference = observation.ownship.velocity
        heading, speed_err = action_follow_errors(
            action.desired_direction, action.desired_speed, reference
        )
        done = index == horizon - 1 or outcome["died"]
        reward = micro_reward(
            _phase_number(phase),
            MicroRewardInputs(
                distance_m=distance,
                heading_error_rad=heading,
                speed_error_mps=speed_err,
                specific_energy=float(outcome["specific_energy"]),
                aggressiveness=float(command.aggressiveness_scalar),
                killed=bool(outcome["killed"]),
                died=bool(outcome["died"]),
                neutralized=int(outcome["neutralized"]),
                elapsed_steps=index + 1,
            ),
        )
        reward["follow"] = follow_match_reward(heading, speed_err)
        reward["total"] = float(reward["total"] + reward["follow"])
        record = serialize_pipeline_step(
            step,
            events={
                "reward": reward["total"],
                "reward_terms": reward,
                "follow_heading_deg": math.degrees(heading),
                "follow_speed_mps": speed_err,
                "log_prob": log_prob,
                "action_raw": action_raw.tolist(),
                "team_reward": 0.0,
                "done": done,
                "died": bool(outcome["died"]),
                "killed": bool(outcome["killed"]),
            },
            features=features,
        )
        record.aggressiveness = float(command.aggressiveness_scalar)
        record.command_pose = command.target_pose.tolist()
        record.command_enemy = command.target_enemy.tolist()
        record.weapon_permit = command.weapon_permit.tolist()
        record.action_attitude = [action.pitch, action.yaw, action.roll, action.accel]
        record.action_direction = action.desired_direction.tolist()
        record.action_speed = float(action.desired_speed)
        record.launch = bool(action.launch)
        nxt = parse_step(live)
        attach_future(record, observation, nxt, add_death_reward=False)
        if outcome["died"]:
            record.events["danger_label"] = 1.0
        episode.append(record)
        if done:
            break
    return episode


def collect_macro_rl_episode(
    substitute,
    frames: list[dict],
    buffer: TrajectoryBuffer,
    episode_id: str,
    phase: str,
    policy_version: str = "learner",
    source: str = "selfplay",
):
    """確率的マクロの行動と log_prob を、短い運動学ロールアウトに残す。"""
    from Agents.MyAgent.agent import MACRO_OUTPUT_DIM, build_entity_tokens, decode_macro, macro_features
    from Agents.MyAgent.training.rl_policy import StochasticMacroPolicy

    policy = StochasticMacroPolicy(substitute.macro.net, MACRO_OUTPUT_DIM)
    learner = build_learned_pipeline(substitute=substitute)
    learner.reset()
    episode = buffer.start_episode(episode_id, phase=phase, source=source, policy_version=policy_version)
    if not frames:
        return episode
    live = copy.deepcopy(frames[0])
    history_steps = []
    horizon = max(len(frames), 1)
    for index in range(horizon):
        history_steps.append(parse_step(live))
        history = ObservationHistory(tuple(history_steps[-8:]))
        observation = history.latest
        step = learner.step(history)
        features = attach_bc_features(history, step)
        grid = np.asarray([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
        features["macro"] = macro_features(
            history,
            step.prediction,
            step.threat,
            step.weapon_count,
            step.danger_batch,
            step.feedback_in,
            grid,
        )
        tokens, mask = build_entity_tokens(observation)
        features["entity_tokens"] = tokens.reshape(-1)
        features["entity_mask"] = mask.astype(np.float64)
        with torch.no_grad():
            comms = features.get("macro_comms")
            comms_t = as_tensor(np.asarray(comms, dtype=np.float64).reshape(-1, 8)) if np.asarray(comms).size else as_tensor(np.zeros((0, 8)))
            entities_t = as_tensor(tokens) if tokens.size else None
            entity_mask_t = torch.as_tensor(mask) if mask.size else None
            sample = policy.act(
                as_tensor(np.asarray(features["macro"], dtype=np.float64)),
                comms_t,
                entities=entities_t,
                entity_mask=entity_mask_t,
            )
        action_raw = sample.action.detach().cpu().numpy().reshape(-1)
        log_prob = float(sample.log_prob.detach().cpu().numpy().reshape(-1)[0])
        stage = int(getattr(learner.macro, "protocol_stage", 1))
        macro = decode_macro(action_raw, observation.ownship.entity_id, observation.ownship.position, stage)
        commanded = np.asarray(macro.command.target_pose[3:6], dtype=np.float64)
        speed = float(np.linalg.norm(commanded))
        direction = commanded / speed if speed > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

        class _Fly:
            desired_direction = direction
            desired_speed = max(speed, 200.0)
            launch = False

        before = np.asarray(observation.ownship.position, dtype=np.float64)
        live, _outcome = step_kinematics(live, _Fly(), dt=float(observation.dt or 1.0))
        after = np.asarray(live["ownship"]["position"], dtype=np.float64)
        closed = float(np.linalg.norm(before) - np.linalg.norm(after))
        done = index == horizon - 1
        record = serialize_pipeline_step(
            step,
            events={
                "reward": closed / 1000.0,
                "log_prob": log_prob,
                "action_raw": action_raw.tolist(),
                "team_reward": closed / 1000.0,
                "done": done,
                "viewpoint": "counter",
            },
            features=features,
        )
        nxt = parse_step(live)
        attach_future(record, observation, nxt, add_death_reward=False)
        episode.append(record)
        if done:
            break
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
