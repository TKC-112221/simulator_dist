"""記録中の戦闘だけ、学習中の方策をサンプルして飛ばす。"""

from __future__ import annotations

import os

import numpy as np
import torch

from Agents.MyAgent.agent import (
    MACRO_OUTPUT_DIM,
    MICRO_OUTPUT_DIM,
    ObservationHistory,
    decode_macro,
    decode_micro,
    encode_history_sequence,
    macro_features,
    match_command_target,
    micro_features,
)
from Agents.MyAgent.training.rl_policy import StochasticMacroPolicy, StochasticMicroPolicy, as_tensor
from Agents.MyAgent.training.vge import select_vge_action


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


def _module_net(module):
    """学習ネットを取り出す。残差混合ラッパなら中の learned を見る。"""
    net = getattr(module, "net", None)
    if net is not None:
        return net
    learned = getattr(module, "learned", None)
    net = getattr(learned, "net", None) if learned is not None else None
    if net is None:
        raise AttributeError(f"{type(module).__name__} has no learned .net")
    return net


def _policies(pipeline, policy_std):
    key = id(pipeline)
    cached = _POLICIES.get(key)
    if cached is None:
        micro = StochasticMicroPolicy(_module_net(pipeline.micro), MICRO_OUTPUT_DIM)
        macro = StochasticMacroPolicy(_module_net(pipeline.macro), MACRO_OUTPUT_DIM)
        _apply_std(micro, macro, policy_std)
        cached = (micro, macro)
        _POLICIES[key] = cached
    return cached


def _future_macro_feature(pipeline, history, result, raw, grid) -> np.ndarray:
    """候補 command を条件にした 1 秒後の予測で、マクロ特徴を作る。"""
    from dataclasses import replace

    observation = history.latest
    stage = int(getattr(pipeline.macro, "protocol_stage", 1))
    decoded = decode_macro(
        np.asarray(raw, dtype=np.float64),
        observation.ownship.entity_id,
        observation.ownship.position,
        stage,
    )
    horizon = float(getattr(getattr(pipeline.predictor, "config", None), "prediction_horizon_s", 1.0))
    prediction = pipeline.predictor.predict(history, command=decoded.command)
    position = np.asarray(observation.ownship.position, dtype=np.float64)
    velocity = np.asarray(observation.ownship.velocity, dtype=np.float64)
    for entity in prediction.entities:
        if entity.kind == "ownship":
            position = np.asarray(entity.position, dtype=np.float64)
            velocity = np.asarray(entity.velocity, dtype=np.float64)
            break
    own = replace(
        observation.ownship,
        position=position,
        velocity=velocity,
        altitude=float(-position[2]),
    )
    nxt = replace(observation, time=float(observation.time) + horizon, ownship=own)
    future = ObservationHistory(tuple(history.steps) + (nxt,))
    return macro_features(
        future,
        prediction,
        result.threat,
        result.weapon_count,
        result.danger_batch,
        result.feedback_in,
        grid,
    )


def comm_counterfactual_delta(pipeline, history, result) -> float:
    """同じ観測で、通信ありと通信ゼロの command 姿勢がどれだけ違うか。"""
    comms = tuple(getattr(result, "ally_comms", ()) or ())
    arguments = (
        history,
        result.prediction,
        result.threat,
        result.weapon_count,
        result.danger_batch,
    )
    with_comm = pipeline.macro.act(*arguments, comms, result.feedback_in)
    silent = pipeline.macro.act(*arguments, (), result.feedback_in)
    delta = np.asarray(silent.command.target_pose, dtype=np.float64) - np.asarray(
        with_comm.command.target_pose, dtype=np.float64
    )
    return float(np.linalg.norm(delta))


def _value_guided_macro(pipeline, history, result, raw, grid) -> np.ndarray | None:
    try:
        def feature_fn(candidate):
            return _future_macro_feature(pipeline, history, result, candidate, grid)

        return select_vge_action(
            raw,
            pipeline.critic.net,
            np.zeros(int(getattr(pipeline.critic.net, "in_dim", 1)), dtype=np.float64),
            use_vge_prob=1.0,
            n=4,
            feature_fn=feature_fn,
        )
    except Exception:
        return None


def _stored_critic_value(pipeline, features) -> float | None:
    net = getattr(getattr(pipeline, "critic", None), "net", None)
    if net is None:
        return None
    try:
        need = int(net.in_dim)
        vec = np.asarray(features, dtype=np.float64).reshape(-1)
        if vec.size < need:
            padded = np.zeros(need, dtype=np.float64)
            padded[: vec.size] = vec
            vec = padded
        else:
            vec = vec[:need]
        return float(net(as_tensor(vec)).reshape(-1)[0].item())
    except Exception:
        return None


_EXPLORE_WARNED = False


def explore_step(pipeline, history, result, policy_std=None):
    """ミクロ位相はミクロだけ、マクロ位相はマクロだけをサンプルする。

    対数確率は推論・BCと同じ前向き（エンティティ列あり）で取る。
    """
    global _EXPLORE_WARNED
    phase = os.environ.get("MYAGENT_PHASE", "")
    if phase not in MICRO_PHASES and phase not in MACRO_PHASES:
        return result, {}
    try:
        micro_policy, macro_policy = _policies(pipeline, policy_std)
    except Exception as exc:
        if not _EXPLORE_WARNED:
            _EXPLORE_WARNED = True
            print(f"explore skip: no stochastic policy ({type(exc).__name__}: {exc})", flush=True)
        return result, {}
    observation = history.latest
    events = {}
    with torch.no_grad():
        if phase in MACRO_PHASES:
            from Agents.MyAgent.agent import build_entity_tokens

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
            tokens, mask = build_entity_tokens(observation)
            entities_t = as_tensor(tokens) if tokens.size else None
            entity_mask_t = None if not mask.size else torch.as_tensor(mask)
            sample = macro_policy.act(
                as_tensor(features),
                as_tensor(comms),
                entities=entities_t,
                entity_mask=entity_mask_t,
            )
            raw = sample.action.detach().cpu().numpy().reshape(-1)
            log_prob = float(sample.log_prob.detach().cpu().numpy().reshape(-1)[0])
            used_vge = False
            if os.environ.get("MYAGENT_VGE") == "1" and hasattr(getattr(pipeline, "critic", None), "net"):
                guided = _value_guided_macro(pipeline, history, result, raw, grid)
                if guided is not None:
                    candidate = np.asarray(guided, dtype=np.float64).reshape(-1)
                    try:
                        fresh, _entropy = macro_policy.evaluate(
                            as_tensor(features),
                            as_tensor(comms),
                            as_tensor(candidate),
                            entities=entities_t,
                            entity_mask=entity_mask_t,
                        )
                        raw = candidate
                        log_prob = float(fresh.detach().cpu().numpy().reshape(-1)[0])
                        used_vge = True
                    except Exception:
                        used_vge = False
            stage = int(getattr(pipeline.macro, "protocol_stage", 1))
            result.macro = decode_macro(raw, observation.ownship.entity_id, observation.ownship.position, stage)
            result.danger = pipeline.danger_model.evaluate(
                observation,
                result.prediction,
                result.threat,
                result.macro.command.aggressiveness_scalar,
            )
            events["log_prob"] = log_prob
            events["action_raw"] = raw.tolist()
            stored = _stored_critic_value(pipeline, features)
            if stored is not None:
                events["value"] = stored
            events["vge"] = 1.0 if used_vge else 0.0
            if os.environ.get("MYAGENT_COMM_CF") == "1":
                try:
                    events["comm_cf_pose_l2"] = comm_counterfactual_delta(pipeline, history, result)
                except Exception:
                    pass
            result.action = pipeline.micro.act(observation, result.prediction, result.danger, result.macro.command)
            return result, events

        features = micro_features(observation, result.prediction, result.danger, result.macro.command)
        history_seq = encode_history_sequence(history)
        sample = micro_policy.act(as_tensor(features), as_tensor(history_seq) if history_seq.size else None)
        raw = sample.action.detach().cpu().numpy()
        target_id = match_command_target(observation, result.macro.command.target_enemy)
        result.action = decode_micro(raw, result.macro.command.weapon_permit, target_id)
        events["log_prob"] = float(sample.log_prob.detach().cpu().numpy().reshape(-1)[0])
        events["action_raw"] = raw.tolist()
    return result, events
