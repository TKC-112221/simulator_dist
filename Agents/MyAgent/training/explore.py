"""記録中の戦闘だけ、学習中の方策をサンプルして飛ばす。"""

from __future__ import annotations

import os

import numpy as np
import torch

from Agents.MyAgent.agent import (
    MACRO_OUTPUT_DIM,
    MICRO_OUTPUT_DIM,
    decode_macro,
    decode_micro,
    encode_history_sequence,
    macro_features,
    micro_features,
)
from Agents.MyAgent.training.rl_policy import StochasticMacroPolicy, StochasticMicroPolicy, as_tensor


MICRO_PHASES = {"p1_micro", "p2_micro", "p3_micro", "p4_micro"}
MACRO_PHASES = {"p5_macro", "p6_hindsight"}
_POLICIES: dict[int, tuple] = {}


def _apply_std(micro, macro, policy_std) -> None:
    if not policy_std:
        return
    if "micro" in policy_std:
        values = torch.as_tensor(policy_std["micro"], dtype=torch.float32).reshape(-1)
        if values.numel() == micro.head.log_std.numel():
            micro.head.log_std.data.copy_(values)
    if "macro" in policy_std:
        values = torch.as_tensor(policy_std["macro"], dtype=torch.float32).reshape(-1)
        if values.numel() == macro.head.log_std.numel():
            macro.head.log_std.data.copy_(values)


def _policies(pipeline, policy_std):
    key = id(pipeline)
    cached = _POLICIES.get(key)
    if cached is None:
        micro = StochasticMicroPolicy(pipeline.micro.net, MICRO_OUTPUT_DIM)
        macro = StochasticMacroPolicy(pipeline.macro.net, MACRO_OUTPUT_DIM)
        _apply_std(micro, macro, policy_std)
        cached = (micro, macro)
        _POLICIES[key] = cached
    return cached


def explore_step(pipeline, history, result, policy_std=None):
    """ミクロ位相はミクロだけ、マクロ位相はマクロだけをサンプルする。

    対数確率は学習側の evaluate と同じ前向き（エンティティ列なし）で取る。
    """
    phase = os.environ.get("MYAGENT_PHASE", "")
    if phase not in MICRO_PHASES and phase not in MACRO_PHASES:
        return result, {}
    micro_policy, macro_policy = _policies(pipeline, policy_std)
    observation = history.latest
    events = {}
    with torch.no_grad():
        if phase in MACRO_PHASES:
            grid = np.asarray(getattr(pipeline.macro, "aggressiveness_grid", [-1.0, 0.0, 1.0]), dtype=np.float64)
            features = macro_features(
                history,
                result.prediction,
                result.threat,
                result.weapon_count,
                result.danger_batch,
                result.feedback_in,
                grid,
            )
            if result.ally_comms:
                comms = np.stack([comm.values for comm in result.ally_comms])
            else:
                comms = np.zeros((0, 8), dtype=np.float64)
            sample = macro_policy.act(as_tensor(features), as_tensor(comms))
            raw = sample.action.detach().cpu().numpy()
            stage = int(getattr(pipeline.macro, "protocol_stage", 1))
            result.macro = decode_macro(raw, observation.ownship.entity_id, observation.ownship.position, stage)
            result.danger = pipeline.danger_model.evaluate(
                observation,
                result.prediction,
                result.threat,
                result.macro.command.aggressiveness_scalar,
            )
            events["log_prob"] = float(sample.log_prob.detach().cpu().numpy().reshape(-1)[0])
            events["action_raw"] = raw.tolist()
            result.action = pipeline.micro.act(observation, result.prediction, result.danger, result.macro.command)
            return result, events

        features = micro_features(observation, result.prediction, result.danger, result.macro.command)
        history_seq = encode_history_sequence(history)
        sample = micro_policy.act(as_tensor(features), as_tensor(history_seq) if history_seq.size else None)
        raw = sample.action.detach().cpu().numpy()
        target_id = observation.enemies[0].entity_id if observation.enemies else ""
        result.action = decode_micro(raw, result.macro.command.weapon_permit, target_id)
        events["log_prob"] = float(sample.log_prob.detach().cpu().numpy().reshape(-1)[0])
        events["action_raw"] = raw.tolist()
    return result, events
