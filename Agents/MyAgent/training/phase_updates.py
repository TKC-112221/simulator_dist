"""位相ごとの 1 回更新。LearnerWorker から呼ばれる。"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from Agents.MyAgent.agent import (
    LOCAL_DIM,
    MACRO_OUTPUT_DIM,
    MICRO_OUTPUT_DIM,
    LearnedSubstitute,
)
from Agents.MyAgent.training.bc import BehaviorCloningTrainer
from Agents.MyAgent.training.ppo import PPOConfig, compute_gae, normalize, ppo_policy_loss
from Agents.MyAgent.training.rl_policy import StochasticMacroPolicy, StochasticMicroPolicy, as_tensor


def _feature(step, key: str) -> np.ndarray | None:
    if not step.features or key not in step.features:
        return None
    return np.asarray(step.features[key], dtype=np.float64)


def _event(step, key: str, default=None):
    events = step.events or {}
    return events.get(key, default)


def update_bc(substitute: LearnedSubstitute, steps, epochs: int = 1) -> dict[str, float]:
    trainer = BehaviorCloningTrainer(substitute)
    return trainer.fit_steps(steps, epochs=epochs, batch_size=32)


def update_predictor(substitute: LearnedSubstitute, steps, lr: float = 1e-3) -> dict[str, float]:
    params = list(substitute.predictor.parameters())
    optim = torch.optim.Adam(params, lr=lr)
    losses = []
    for step in steps:
        feats = step.features or {}
        teacher = step.teacher or {}
        if "history" not in feats or "local" not in feats or "prediction" not in teacher:
            continue
        local = np.asarray(feats["local"], dtype=np.float64)
        if local.size == 0:
            continue
        history_t = as_tensor(feats["history"])
        local_t = as_tensor(local.reshape(-1, LOCAL_DIM))
        pred = substitute.predictor.net(history_t, local_t)
        target = as_tensor(teacher["prediction"]).reshape_as(pred)
        loss = torch.mean((pred - target) ** 2)
        optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        losses.append(float(loss.item()))
    return {"pred_loss": float(np.mean(losses) if losses else 0.0), "samples": float(len(losses))}


def update_danger(substitute: LearnedSubstitute, steps, lr: float = 1e-3) -> dict[str, float]:
    params = list(substitute.danger_model.parameters())
    optim = torch.optim.Adam(params, lr=lr)
    losses = []
    for step in steps:
        feats = step.features or {}
        if "danger" not in feats:
            continue
        # hit/neutralize ラベルがあれば BCE、無ければ教師 MSE
        label = _event(step, "danger_label", None)
        pred = substitute.danger_model.net(as_tensor(feats["danger"]))
        if label is None:
            teacher = (step.teacher or {}).get("danger")
            if teacher is None:
                continue
            target = as_tensor(teacher).reshape_as(pred)
            loss = torch.mean((pred - target) ** 2)
        else:
            # pred は tanh 空間。確率へ写して BCE
            prob = 0.5 * (pred.reshape(-1)[0] + 1.0)
            target = torch.tensor(float(label), dtype=torch.float32)
            loss = nn.functional.binary_cross_entropy(prob.clamp(1e-4, 1 - 1e-4), target)
        optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        losses.append(float(loss.item()))
    return {"danger_loss": float(np.mean(losses) if losses else 0.0), "samples": float(len(losses))}


def _micro_batch(steps) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    features, actions, old_lp, rewards, dones = [], [], [], [], []
    for step in steps:
        feat = _feature(step, "micro")
        action = _event(step, "action_raw")
        log_prob = _event(step, "log_prob")
        reward = _event(step, "reward", 0.0)
        if feat is None or action is None or log_prob is None:
            continue
        action_arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if action_arr.size != MICRO_OUTPUT_DIM:
            continue
        features.append(np.asarray(feat, dtype=np.float64).reshape(-1))
        actions.append(action_arr)
        old_lp.append(float(log_prob))
        rewards.append(float(reward))
        dones.append(1.0 if _event(step, "done", False) else 0.0)
    if not features:
        return None
    return (
        as_tensor(np.stack(features)),
        as_tensor(np.stack(actions)),
        as_tensor(np.asarray(old_lp)),
        as_tensor(np.asarray(rewards)),
        as_tensor(np.asarray(dones)),
    )


def update_micro_ppo(
    substitute: LearnedSubstitute,
    steps,
    policy: StochasticMicroPolicy | None = None,
    lr: float = 1e-4,
    config: PPOConfig | None = None,
) -> dict[str, float]:
    config = config or PPOConfig()
    batch = _micro_batch(steps)
    if batch is None:
        # フォールバック: BC 風 MSE（ログ確率が無いオフラインバッファ向け）
        return _micro_mse_fallback(substitute, steps, lr=lr)

    features, actions, old_lp, rewards, dones = batch
    policy = policy or StochasticMicroPolicy(substitute.micro.net, MICRO_OUTPUT_DIM)
    # 価値はミクロ特徴から簡易線形ヘッド相当で Critic ネットを流用できないので、
    # ここでは reward の移動平均を value 代理にし、方策のみ PPO する。
    values_np = np.zeros(len(rewards), dtype=np.float64)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = float(rewards[index].item()) + config.gamma * running * (1.0 - float(dones[index].item()))
        values_np[index] = running
    advantages, returns = compute_gae(
        rewards.detach().cpu().numpy(),
        values_np,
        dones.detach().cpu().numpy(),
        gamma=config.gamma,
        lam=config.lam,
    )
    advantages_t = as_tensor(normalize(advantages))
    returns_t = as_tensor(returns)

    params = list(substitute.micro.parameters()) + list(policy.head.parameters())
    optim = torch.optim.Adam(params, lr=lr)
    stats = {"policy_loss": [], "entropy": []}
    n = features.shape[0]
    order = np.random.permutation(n)
    for _ in range(config.epochs):
        for start in range(0, n, config.minibatch):
            idx = order[start:start + config.minibatch]
            if len(idx) == 0:
                continue
            feat = features[idx]
            act = actions[idx]
            log_prob, entropy = policy.evaluate(feat, act)
            adv = advantages_t[idx]
            p_loss = ppo_policy_loss(log_prob, old_lp[idx], adv, config.clip_eps)
            loss = p_loss - config.entropy_coef * entropy.mean()
            # 価値回帰の代理: 平均アクションへの小さな BC 正則化はしない
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, config.max_grad_norm)
            optim.step()
            stats["policy_loss"].append(float(p_loss.item()))
            stats["entropy"].append(float(entropy.mean().item()))
    return {
        "policy_loss": float(np.mean(stats["policy_loss"]) if stats["policy_loss"] else 0.0),
        "entropy": float(np.mean(stats["entropy"]) if stats["entropy"] else 0.0),
        "mean_return": float(np.mean(returns) if len(returns) else 0.0),
        "samples": float(n),
    }


def _micro_mse_fallback(substitute: LearnedSubstitute, steps, lr: float) -> dict[str, float]:
    params = list(substitute.micro.parameters())
    optim = torch.optim.Adam(params, lr=lr)
    losses = []
    for step in steps:
        feats = step.features or {}
        teacher = step.teacher or {}
        if "micro" not in feats or "micro" not in teacher:
            continue
        pred = substitute.micro.net(as_tensor(feats["micro"]))
        target = as_tensor(teacher["micro"]).reshape_as(pred)
        loss = torch.mean((pred - target) ** 2)
        optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        losses.append(float(loss.item()))
    return {"policy_loss": float(np.mean(losses) if losses else 0.0), "samples": float(len(losses)), "fallback_mse": 1.0}


def update_macro_ppo(
    substitute: LearnedSubstitute,
    steps,
    policy: StochasticMacroPolicy | None = None,
    lr: float = 1e-4,
    config: PPOConfig | None = None,
    update_actor: bool = True,
) -> dict[str, float]:
    config = config or PPOConfig()
    features, comms, actions, old_lp, rewards, dones, values = [], [], [], [], [], [], []
    for step in steps:
        feat = _feature(step, "macro")
        action = _event(step, "action_raw")
        log_prob = _event(step, "log_prob")
        if feat is None:
            continue
        features.append(feat)
        comm = _feature(step, "macro_comms")
        if comm is None or np.asarray(comm).size == 0:
            comms.append(np.zeros((0, 8), dtype=np.float64))
        else:
            comms.append(np.asarray(comm, dtype=np.float64).reshape(-1, 8))
        if action is None:
            # 教師マクロへ MSE
            teacher = (step.teacher or {}).get("macro")
            if teacher is None:
                features.pop()
                comms.pop()
                continue
            actions.append(np.asarray(teacher, dtype=np.float64).reshape(MACRO_OUTPUT_DIM))
            old_lp.append(0.0)
        else:
            actions.append(np.asarray(action, dtype=np.float64).reshape(MACRO_OUTPUT_DIM))
            old_lp.append(float(log_prob) if log_prob is not None else 0.0)
        rewards.append(float(_event(step, "reward", 0.0)))
        dones.append(1.0 if _event(step, "done", False) else 0.0)
        values.append(float(_event(step, "value", 0.0)))
    if not features:
        return {"policy_loss": 0.0, "value_loss": 0.0, "samples": 0.0}

    # Critic 更新（常に）
    critic_params = list(substitute.critic.parameters())
    critic_optim = torch.optim.Adam(critic_params, lr=lr)
    # 簡易: 各ステップの reward リターンを教師に
    returns_np = np.zeros(len(rewards), dtype=np.float64)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = rewards[index] + config.gamma * running * (1.0 - dones[index])
        returns_np[index] = running
    value_losses = []
    for feat, ret in zip(features, returns_np):
        # critic_features は重いので、マクロ特徴を ValueNet 入力に切り詰めて使う学習用ショートカット
        # 本番では collector が critic 特徴を書く。なければゼロ埋め。
        vec = np.asarray(feat, dtype=np.float64).reshape(-1)
        need = substitute.critic.net.in_dim
        if vec.size < need:
            padded = np.zeros(need, dtype=np.float64)
            padded[: vec.size] = vec
            vec = padded
        else:
            vec = vec[:need]
        value = substitute.critic.net(as_tensor(vec))
        loss = (value - torch.tensor(float(ret), dtype=torch.float32)) ** 2
        critic_optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(critic_params, 1.0)
        critic_optim.step()
        value_losses.append(float(loss.item()))

    policy_loss = 0.0
    entropy = 0.0
    has_log_prob = any(lp != 0.0 for lp in old_lp) or any(
        _event(step, "log_prob") is not None for step in steps
    )
    if update_actor and has_log_prob:
        policy = policy or StochasticMacroPolicy(substitute.macro.net, MACRO_OUTPUT_DIM)
        params = list(substitute.macro.parameters()) + list(policy.head.parameters())
        optim = torch.optim.Adam(params, lr=lr)
        advantages, _ = compute_gae(
            np.asarray(rewards),
            np.asarray(values) if any(values) else returns_np,
            np.asarray(dones),
            gamma=config.gamma,
            lam=config.lam,
        )
        adv_t = as_tensor(normalize(advantages))
        losses = []
        ents = []
        for index, feat in enumerate(features):
            if old_lp[index] == 0.0:
                pred = substitute.macro.net(as_tensor(feat), as_tensor(comms[index]))
                target = as_tensor(actions[index])
                loss = torch.mean((pred - target) ** 2)
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                optim.step()
                losses.append(float(loss.item()))
                continue
            log_p, ent = policy.evaluate(as_tensor(feat), as_tensor(comms[index]), as_tensor(actions[index]))
            p_loss = ppo_policy_loss(log_p, as_tensor([old_lp[index]]), adv_t[index:index + 1], config.clip_eps)
            loss = p_loss - config.entropy_coef * ent.mean()
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            losses.append(float(p_loss.item()))
            ents.append(float(ent.mean().item()))
        policy_loss = float(np.mean(losses) if losses else 0.0)
        entropy = float(np.mean(ents) if ents else 0.0)
    elif update_actor:
        # 教師マクロ MSE
        params = list(substitute.macro.parameters())
        optim = torch.optim.Adam(params, lr=lr)
        losses = []
        for feat, comm, act in zip(features, comms, actions):
            pred = substitute.macro.net(as_tensor(feat), as_tensor(comm))
            target = as_tensor(act).reshape_as(pred)
            loss = torch.mean((pred - target) ** 2)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            losses.append(float(loss.item()))
        policy_loss = float(np.mean(losses) if losses else 0.0)

    return {
        "policy_loss": policy_loss,
        "value_loss": float(np.mean(value_losses) if value_losses else 0.0),
        "entropy": entropy,
        "samples": float(len(features)),
    }


def dispatch_phase_update(
    phase: str,
    substitute: LearnedSubstitute,
    steps,
    *,
    source_mix: str = "selfplay",
    micro_policy: StochasticMicroPolicy | None = None,
    macro_policy: StochasticMacroPolicy | None = None,
) -> dict[str, Any]:
    if phase == "bc":
        return update_bc(substitute, steps)
    if phase == "p0_predictor":
        return update_predictor(substitute, steps)
    if phase in ("p1_micro", "p2_micro", "p3_micro", "p4_micro"):
        return update_micro_ppo(substitute, steps, policy=micro_policy)
    if phase == "p4b_danger":
        return update_danger(substitute, steps)
    if phase == "p5_macro":
        return update_macro_ppo(substitute, steps, policy=macro_policy, update_actor=True)
    if phase == "p6_hindsight":
        # rule は critic のみ、selfplay は actor+critic。呼び出し側で steps を絞る想定だが、
        # ここでも source_mix を見る。
        update_actor = source_mix != "rule"
        return update_macro_ppo(substitute, steps, policy=macro_policy, update_actor=update_actor)
    return {"skipped": 1.0}
