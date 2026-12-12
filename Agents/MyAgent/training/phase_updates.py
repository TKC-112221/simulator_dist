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
from Agents.MyAgent.training.hindsight import best_chunk_targets
from Agents.MyAgent.training.ppo import PPOConfig, compute_gae, normalize, ppo_policy_loss
from Agents.MyAgent.training.rl_policy import StochasticMacroPolicy, StochasticMicroPolicy, as_tensor


MINIBATCH = 256
VALUE_CLIP = 0.2
_ADAM: dict[tuple, torch.optim.Optimizer] = {}


def _param_device(module: nn.Module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _adam(params, lr: float) -> torch.optim.Optimizer | None:
    live = [param for param in params if param.requires_grad]
    if not live:
        return None
    key = (tuple(id(param) for param in live), float(lr))
    found = _ADAM.get(key)
    if found is None:
        found = torch.optim.Adam(live, lr=lr)
        _ADAM[key] = found
    return found


def _feature(step, key: str) -> np.ndarray | None:
    if not step.features or key not in step.features:
        return None
    return np.asarray(step.features[key], dtype=np.float64)


def _event(step, key: str, default=None):
    events = step.events or {}
    return events.get(key, default)


_BC_TRAINERS: dict[int, BehaviorCloningTrainer] = {}


def update_bc(substitute: LearnedSubstitute, steps, epochs: int = 1) -> dict[str, float]:
    trainer = _BC_TRAINERS.get(id(substitute))
    if trainer is None:
        trainer = BehaviorCloningTrainer(substitute)
        _BC_TRAINERS[id(substitute)] = trainer
    return trainer.fit_steps(steps, epochs=epochs, batch_size=MINIBATCH)


def _prediction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """位置・速度は実測へ。確信度は、その誤差が小さいほど高くなるよう合わせる。"""
    if pred.dim() == 3:
        pred = pred.reshape(-1, pred.shape[-1])
        target = target.reshape(-1, target.shape[-1])
        if valid is not None:
            valid = valid.reshape(-1)
    if valid is None:
        valid = torch.ones(pred.shape[0], dtype=torch.bool, device=pred.device)
    present = valid & (target[:, 6] > 0)
    if bool(present.any()):
        state = torch.mean((pred[present, :6] - target[present, :6]) ** 2)
        error = (pred[present, :6] - target[present, :6]).abs().mean(dim=-1).detach()
        confidence = torch.tanh(1.0 - error * 5.0)
        confidence_loss = torch.mean((pred[present, 6] - confidence) ** 2)
    else:
        state = pred.new_zeros(())
        confidence_loss = pred.new_zeros(())
    missing = valid & ~present
    if bool(missing.any()):
        confidence_loss = confidence_loss + torch.mean((pred[missing, 6] + 1.0) ** 2)
    return state + confidence_loss


def _pad_rows(rows: list[np.ndarray], width: int) -> tuple[np.ndarray, np.ndarray]:
    count = max((int(row.shape[0]) for row in rows), default=0)
    batch = len(rows)
    padded = np.zeros((batch, count, width), dtype=np.float64)
    mask = np.zeros((batch, count), dtype=np.bool_)
    for index, row in enumerate(rows):
        taken = int(row.shape[0])
        if taken == 0:
            continue
        padded[index, :taken] = row
        mask[index, :taken] = True
    return padded, mask


def update_predictor(substitute: LearnedSubstitute, steps, lr: float = 1e-3) -> dict[str, float]:
    """教師はルールの外挿ではなく、次ステップの観測。"""
    device = _param_device(substitute.predictor.net)
    samples = []
    for step in steps:
        feats = step.features or {}
        teacher = step.teacher or {}
        if "history" not in feats or "local" not in feats or "next_state" not in teacher:
            continue
        local = np.asarray(feats["local"], dtype=np.float64).reshape(-1, LOCAL_DIM)
        target = np.asarray(teacher["next_state"], dtype=np.float64).reshape(-1, 7)
        if local.size == 0 or target.shape[0] != local.shape[0]:
            continue
        samples.append((np.asarray(feats["history"], dtype=np.float64).reshape(-1), local, target))
    if not samples:
        return {"pred_loss": 0.0, "samples": 0.0}
    params = list(substitute.predictor.parameters())
    optim = _adam(params, lr)
    if optim is None:
        return {"pred_loss": 0.0, "samples": float(len(samples))}
    losses = []
    order = np.random.permutation(len(samples))
    for start in range(0, len(order), MINIBATCH):
        chunk = [samples[int(index)] for index in order[start:start + MINIBATCH]]
        histories = as_tensor(np.stack([item[0] for item in chunk]), device=device)
        locals_np, valid_np = _pad_rows([item[1] for item in chunk], LOCAL_DIM)
        targets_np, _ = _pad_rows([item[2] for item in chunk], 7)
        pred = substitute.predictor.net(
            histories,
            as_tensor(locals_np, device=device),
            entity_mask=torch.as_tensor(valid_np, device=device),
        )
        loss = _prediction_loss(pred, as_tensor(targets_np, device=device), torch.as_tensor(valid_np, device=device))
        optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        losses.append(float(loss.item()))
    return {"pred_loss": float(np.mean(losses) if losses else 0.0), "samples": float(len(samples))}


def _danger_prediction(substitute: LearnedSubstitute, feats: dict) -> torch.Tensor:
    flat = as_tensor(feats["danger"])
    tokens = feats.get("entity_tokens")
    kwargs = {"features": flat}
    if tokens is not None and np.asarray(tokens).size:
        tok = np.asarray(tokens, dtype=np.float64).reshape(-1, LOCAL_DIM)
        kwargs["tokens"] = as_tensor(tok)
        mask = feats.get("entity_mask")
        if mask is not None:
            kwargs["mask"] = torch.as_tensor(np.asarray(mask, dtype=np.float64) > 0.5)
        scalars = feats.get("danger_scalars")
        if scalars is not None:
            kwargs["scalars"] = as_tensor(scalars)
    return substitute.danger_model.net(**kwargs)


def update_danger(substitute: LearnedSubstitute, steps, lr: float = 1e-3) -> dict[str, float]:
    device = _param_device(substitute.danger_model.net)
    token_rows = []
    flat_rows = []
    for step in steps:
        feats = step.features or {}
        if "danger" not in feats:
            continue
        label = _event(step, "danger_label", None)
        if label is None:
            continue
        tokens = feats.get("entity_tokens")
        if tokens is not None and np.asarray(tokens).size:
            token_rows.append((feats, float(label)))
        else:
            flat_rows.append((feats, float(label)))
    params = list(substitute.danger_model.parameters())
    optim = _adam(params, lr)
    usable = token_rows + flat_rows
    if optim is None or not usable:
        return {"danger_loss": 0.0, "samples": 0.0, "skipped_unlabeled": 1.0}
    losses = []

    def _fit(chunk, batched_tokens: bool) -> None:
        labels = torch.tensor([label for _, label in chunk], dtype=torch.float32, device=device)
        if batched_tokens:
            tokens_np, mask_np = _pad_rows(
                [np.asarray(feats["entity_tokens"], dtype=np.float64).reshape(-1, LOCAL_DIM) for feats, _ in chunk],
                LOCAL_DIM,
            )
            scalar_need = int(substitute.danger_model.net.scalar[0].in_features)
            scalar_np = np.zeros((len(chunk), scalar_need), dtype=np.float64)
            flat_rows_np = [np.asarray(feats["danger"], dtype=np.float64).reshape(-1) for feats, _ in chunk]
            flat_width = max(row.size for row in flat_rows_np)
            flat_np = np.zeros((len(chunk), flat_width), dtype=np.float64)
            for index, (feats, _) in enumerate(chunk):
                raw = feats.get("danger_scalars")
                if raw is not None:
                    row = np.asarray(raw, dtype=np.float64).reshape(-1)
                    taken = min(scalar_need, row.size)
                    scalar_np[index, :taken] = row[:taken]
                flat_np[index, : flat_rows_np[index].size] = flat_rows_np[index]
            raw = substitute.danger_model.net(
                features=as_tensor(flat_np, device=device),
                tokens=as_tensor(tokens_np, device=device),
                mask=torch.as_tensor(mask_np, device=device),
                scalars=as_tensor(scalar_np, device=device),
                logits=True,
            )
        else:
            flat_need = int(substitute.danger_model.net.flat_fallback.in_dim)
            flat_np = np.zeros((len(chunk), flat_need), dtype=np.float64)
            for index, (feats, _) in enumerate(chunk):
                row = np.asarray(feats["danger"], dtype=np.float64).reshape(-1)
                taken = min(flat_need, row.size)
                flat_np[index, :taken] = row[:taken]
            raw = substitute.danger_model.net(features=as_tensor(flat_np, device=device), logits=True)
        # tanh の端では勾配が消える。被弾期待は tanh の前の値で合わせる。
        raw = raw.reshape(-1)
        target = (labels * 2.0 - 1.0).clamp(-0.999, 0.999)
        target_logit = 0.5 * torch.log((1.0 + target) / (1.0 - target))
        loss = nn.functional.mse_loss(raw, target_logit)
        optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        with torch.no_grad():
            prob = (0.5 * (torch.tanh(raw) + 1.0)).clamp(1e-4, 1.0 - 1e-4)
            reported = nn.functional.binary_cross_entropy(prob, labels)
        losses.append(float(reported.item()))

    for rows, use_tokens in ((token_rows, True), (flat_rows, False)):
        if not rows:
            continue
        order = np.random.permutation(len(rows))
        for start in range(0, len(order), MINIBATCH):
            chunk = [rows[int(index)] for index in order[start:start + MINIBATCH]]
            _fit(chunk, use_tokens)
    return {"danger_loss": float(np.mean(losses) if losses else 0.0), "samples": float(len(usable))}


def _split_trajectories(steps):
    """機体ごとに時系列を切る。エピソードが変わって時刻が戻ったら別軌道。"""
    buckets: dict[str, list] = {}
    finished = []
    for step in steps:
        own_id = str(getattr(step, "own_id", "") or "own")
        trajectory = _event(step, "trajectory_id", None)
        key = own_id if not trajectory else f"{trajectory}:{own_id}"
        series = buckets.setdefault(key, [])
        if series and float(step.time) + 1e-6 < float(series[-1].time):
            finished.append(series)
            series = [step]
            buckets[key] = series
        else:
            series.append(step)
    finished.extend(series for series in buckets.values() if series)
    return finished


def _history_tensor(feats: dict):
    seq = feats.get("history_seq")
    seq_len = feats.get("history_seq_len")
    width = feats.get("step_width")
    if seq is None or seq_len is None or width is None:
        return None
    length = int(np.asarray(seq_len).reshape(-1)[0])
    width_i = int(np.asarray(width).reshape(-1)[0])
    if length <= 0 or width_i <= 0:
        return None
    return as_tensor(np.asarray(seq, dtype=np.float64).reshape(length, width_i))


def _micro_batch(steps):
    features, actions, old_lp, rewards, dones, histories = [], [], [], [], [], []
    for step in steps:
        feats = step.features or {}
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
        histories.append(_history_tensor(feats))
    if not features:
        return None
    return (
        as_tensor(np.stack(features)),
        as_tensor(np.stack(actions)),
        as_tensor(np.asarray(old_lp)),
        as_tensor(np.asarray(rewards)),
        as_tensor(np.asarray(dones)),
        histories,
    )


def _evaluate_micro_rows(policy, features, actions, histories, idx) -> tuple[torch.Tensor, torch.Tensor]:
    chosen = [int(row) for row in np.asarray(idx).reshape(-1)]
    sel = torch.as_tensor(chosen, dtype=torch.long, device=features.device)
    feat = features[sel]
    act = actions[sel]
    selected = [histories[row] for row in chosen]
    if all(item is None for item in selected):
        return policy.evaluate(feat, act, None)
    if any(item is None for item in selected):
        log_probs = []
        entropies = []
        for row_feat, row_act, history in zip(feat, act, selected):
            history_t = None if history is None else history.to(device=feat.device, dtype=feat.dtype)
            log_prob, entropy = policy.evaluate(row_feat, row_act, history_t)
            log_probs.append(log_prob.reshape(-1)[0])
            entropies.append(entropy.reshape(-1)[0])
        return torch.stack(log_probs), torch.stack(entropies)
    width = int(selected[0].shape[-1])
    lengths = [int(item.shape[0]) for item in selected]
    seq = feat.new_zeros(len(selected), max(lengths), width)
    for index, history in enumerate(selected):
        seq[index, : lengths[index]] = history.to(device=feat.device, dtype=feat.dtype)
    return policy.evaluate(feat, act, seq, torch.tensor(lengths, dtype=torch.long))


def _follow_means(steps) -> dict[str, float]:
    headings, speeds = [], []
    for step in steps:
        heading = _event(step, "follow_heading_deg", None)
        speed = _event(step, "follow_speed_mps", None)
        if heading is None or speed is None:
            continue
        headings.append(float(heading))
        speeds.append(float(speed))
    if not headings:
        return {}
    return {
        "follow_heading_deg": float(np.mean(headings)),
        "follow_speed_mps": float(np.mean(speeds)),
    }


def update_micro_ppo(
    substitute: LearnedSubstitute,
    steps,
    policy: StochasticMicroPolicy | None = None,
    lr: float = 1e-4,
    config: PPOConfig | None = None,
) -> dict[str, float]:
    """対数確率のある軌道だけを、位相報酬で PPO する。ルール操縦への二乗誤差には戻さない。"""
    config = config or PPOConfig()
    feature_rows, action_rows, old_rows, adv_rows, ret_rows, history_rows = [], [], [], [], [], []
    for series in _split_trajectories(steps):
        batch = _micro_batch(series)
        if batch is None:
            continue
        features, actions, old_lp, rewards, dones, histories = batch
        dones = dones.clone()
        dones[-1] = 1.0
        # 価値ベースラインに MC 収益を入れると GAE のadvantageがほぼ0になり、
        # policy_loss が常に消える。価値ヘッドが無いのでゼロベースラインの
        # Monte-Carlo 方策勾配として扱う。
        values_np = np.zeros(len(rewards), dtype=np.float64)
        advantages, returns = compute_gae(
            rewards.detach().cpu().numpy(),
            values_np,
            dones.detach().cpu().numpy(),
            gamma=config.gamma,
            lam=config.lam,
        )
        feature_rows.append(features)
        action_rows.append(actions)
        old_rows.append(old_lp)
        adv_rows.append(advantages)
        ret_rows.append(returns)
        history_rows.append(histories)
    follow = _follow_means(steps)
    if not feature_rows:
        return {"policy_loss": 0.0, "entropy": 0.0, "mean_return": 0.0, "samples": 0.0, **follow}

    device = _param_device(substitute.micro.net)
    features = torch.cat(feature_rows, dim=0).to(device)
    actions = torch.cat(action_rows, dim=0).to(device)
    old_lp = torch.cat(old_rows, dim=0).to(device)
    histories = [item for group in history_rows for item in group]
    advantages = np.concatenate(adv_rows)
    returns = np.concatenate(ret_rows)
    advantages_t = as_tensor(normalize(advantages), device=device)
    policy = policy or StochasticMicroPolicy(substitute.micro.net, MICRO_OUTPUT_DIM)
    policy.to(device)
    params = list(substitute.micro.parameters()) + list(policy.head.parameters())
    optim = _adam(params, lr)
    stats = {"policy_loss": [], "entropy": []}
    n = features.shape[0]
    if optim is None:
        return {
            "policy_loss": 0.0,
            "entropy": 0.0,
            "mean_return": float(np.mean(returns) if len(returns) else 0.0),
            "samples": float(n),
            **follow,
        }
    order = np.random.permutation(n)
    for _ in range(config.epochs):
        for start in range(0, n, config.minibatch):
            idx = order[start:start + config.minibatch]
            if len(idx) == 0:
                continue
            index = torch.as_tensor(idx, dtype=torch.long, device=device)
            log_prob, entropy = _evaluate_micro_rows(policy, features, actions, histories, idx)
            p_loss = ppo_policy_loss(log_prob, old_lp[index], advantages_t[index], config.clip_eps)
            loss = p_loss - config.entropy_coef * entropy.mean()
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
        **follow,
    }


def _critic_vector(substitute: LearnedSubstitute, feat) -> torch.Tensor:
    vec = np.asarray(feat, dtype=np.float64).reshape(-1)
    need = substitute.critic.net.in_dim
    if vec.size < need:
        padded = np.zeros(need, dtype=np.float64)
        padded[: vec.size] = vec
        vec = padded
    else:
        vec = vec[:need]
    return as_tensor(vec)


def _use_actor(step, update_actor: bool) -> bool:
    if not update_actor:
        return False
    flag = _event(step, "train_actor", None)
    if flag is None:
        return True
    return float(flag) != 0.0


def _rule_viewpoint(step) -> bool:
    """ドクトリンやルール相手の軌道。行動の正解としては使わない。"""
    return str(_event(step, "viewpoint", "") or "") == "tactic"


def update_macro_ppo(
    substitute: LearnedSubstitute,
    steps,
    policy: StochasticMacroPolicy | None = None,
    lr: float = 1e-4,
    config: PPOConfig | None = None,
    update_actor: bool = True,
) -> dict[str, float]:
    """自己対戦は記録した行動でアクターとクリティックを更新する。

    ドクトリンやルール相手の軌道はアクターへ写さない。勝敗のある状態だけを
    クリティックの非対称チャンク損失に渡す。
    """
    config = config or PPOConfig()
    critic_rows = []
    actor_rows = []
    return_chunks = []
    for series in _split_trajectories(steps):
        packed = []
        for step in series:
            if _feature(step, "macro") is None:
                continue
            packed.append(step)
        if not packed:
            continue
        # 報酬も終端もない見本は、価値の教師にも行動の教師にもしない。
        has_outcome = any(
            abs(float(_event(step, "team_reward", 0.0))) > 0.0 or bool(_event(step, "done", False))
            for step in packed
        )
        if not has_outcome:
            continue
        rewards = np.asarray([float(_event(step, "team_reward", 0.0)) for step in packed], dtype=np.float64)
        dones = np.asarray([1.0 if _event(step, "done", False) else 0.0 for step in packed], dtype=np.float64)
        dones[-1] = 1.0
        returns = np.zeros(len(rewards), dtype=np.float64)
        running = 0.0
        for index in range(len(rewards) - 1, -1, -1):
            running = rewards[index] + config.gamma * running * (1.0 - dones[index])
            returns[index] = running
        return_chunks.append(returns)
        # 記録された価値があるステップだけをベースラインに使う。無いときはゼロ
        # （returnsを入れるとadvantageが潰れてactorが学習しない）。
        stored_values = np.asarray(
            [float(_event(step, "value", 0.0)) for step in packed],
            dtype=np.float64,
        )
        has_value = any("value" in (step.events or {}) for step in packed)
        baseline = stored_values if has_value else np.zeros_like(returns)
        # オフポリシー価値は短い窓だけ。全残りを混ぜると終端勝敗で序盤が飽和しやすい。
        chunk_targets = best_chunk_targets(
            rewards,
            baseline,
            gamma=config.gamma,
            windows=(3, 5, 10),
            include_remainder=False,
        )
        advantages, _ = compute_gae(rewards, baseline, dones, gamma=config.gamma, lam=config.lam)
        for step, ret, advantage, chunk_target in zip(packed, returns, advantages, chunk_targets):
            feat = _feature(step, "macro")
            # ルール軌跡は局所チャンク収益だけを価値へ上げる。自己対戦は通常の収益。
            offpolicy = _rule_viewpoint(step) or not _use_actor(step, update_actor)
            target = float(chunk_target if offpolicy else ret)
            events = step.events or {}
            if "value" in events:
                old = float(events["value"])
                target = float(np.clip(target, old - VALUE_CLIP, old + VALUE_CLIP))
            weight = float(_event(step, "is_weight", 1.0))
            critic_rows.append((feat, target, offpolicy, weight))
            if offpolicy and float(advantage) > 0.0:
                try:
                    from Agents.MyAgent.training.tactical_init import remember_tactical_snapshot

                    remember_tactical_snapshot({
                        "time": float(step.time),
                        "own_id": str(step.own_id),
                        "team_reward": float(_event(step, "team_reward", 0.0)),
                        "advantage": float(advantage),
                    })
                except Exception:
                    pass
            action = _event(step, "action_raw")
            log_prob = _event(step, "log_prob")
            if offpolicy or action is None or log_prob is None:
                continue
            action_arr = np.asarray(action, dtype=np.float64).reshape(-1)
            if action_arr.size != MACRO_OUTPUT_DIM:
                continue
            comm = _feature(step, "macro_comms")
            if comm is None or np.asarray(comm).size == 0:
                comm = np.zeros((0, 8), dtype=np.float64)
            else:
                comm = np.asarray(comm, dtype=np.float64).reshape(-1, 8)
            tokens = _feature(step, "entity_tokens")
            mask = _feature(step, "entity_mask")
            if tokens is None or np.asarray(tokens).size == 0:
                tokens = np.zeros((0, LOCAL_DIM), dtype=np.float64)
                mask = np.zeros(0, dtype=np.float64)
            else:
                tokens = np.asarray(tokens, dtype=np.float64).reshape(-1, LOCAL_DIM)
                if mask is None:
                    mask = np.ones(tokens.shape[0], dtype=np.float64)
                else:
                    mask = np.asarray(mask, dtype=np.float64).reshape(-1)
            augmented = bool(_event(step, "hindsight_augmented", 0.0))
            actor_rows.append(
                (feat, comm, action_arr, float(log_prob), float(advantage), augmented, tokens, mask)
            )

    if not critic_rows:
        return {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "mean_return": 0.0,
            "samples": 0.0,
        }

    device = _param_device(substitute.critic.net)
    critic_params = list(substitute.critic.parameters())
    critic_optim = _adam(critic_params, lr)
    value_losses = []
    if critic_optim is not None:
        feats = torch.stack([_critic_vector(substitute, feat).to(device) for feat, _ret, _off, _w in critic_rows])
        returns_t = torch.tensor([ret for _feat, ret, _off, _w in critic_rows], dtype=torch.float32, device=device)
        offpolicy_t = torch.tensor([off for _feat, _ret, off, _w in critic_rows], dtype=torch.bool, device=device)
        weight_t = torch.tensor([w for _feat, _ret, _off, w in critic_rows], dtype=torch.float32, device=device)
        order = np.random.permutation(len(critic_rows))
        for start in range(0, len(order), config.minibatch):
            index = torch.as_tensor(order[start:start + config.minibatch], dtype=torch.long, device=device)
            value = substitute.critic.net(feats[index]).reshape(-1)
            residual = returns_t[index] - value
            # オフポリシーは V が目標を下回るときだけ罰する。上回るチャンクは 0。
            squared = torch.where(offpolicy_t[index], torch.relu(residual) ** 2, residual ** 2)
            weights = weight_t[index]
            loss = torch.sum(squared * weights) / weights.sum().clamp_min(1e-6)
            critic_optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(critic_params, 1.0)
            critic_optim.step()
            value_losses.append(float(loss.item()))

    policy_loss = 0.0
    entropy = 0.0
    if actor_rows:
        policy = policy or StochasticMacroPolicy(substitute.macro.net, MACRO_OUTPUT_DIM)
        policy.to(device)
        params = list(substitute.macro.parameters()) + list(policy.head.parameters())
        optim = _adam(params, lr)
        if optim is not None:
            advantages = normalize(np.asarray([row[4] for row in actor_rows], dtype=np.float64))
            feature_dim = int(substitute.macro.net.feature_dim)
            feat_np = np.zeros((len(actor_rows), feature_dim), dtype=np.float64)
            for index, row in enumerate(actor_rows):
                vec = np.asarray(row[0], dtype=np.float64).reshape(-1)
                taken = min(feature_dim, vec.size)
                feat_np[index, :taken] = vec[:taken]
            feat_t = as_tensor(feat_np, device=device)
            action_t = as_tensor(np.stack([row[2] for row in actor_rows]), device=device)
            old_t = as_tensor(np.asarray([row[3] for row in actor_rows], dtype=np.float64), device=device)
            adv_t = as_tensor(advantages, device=device)
            hindsight = np.asarray([bool(row[5]) for row in actor_rows], dtype=bool)
            comms = [np.asarray(row[1], dtype=np.float64).reshape(-1, 8) for row in actor_rows]
            comm_width = max((int(comm.shape[0]) for comm in comms), default=0)
            if comm_width == 0:
                comm_t = feat_t.new_zeros(len(actor_rows), 0, 8)
                comm_mask = None
            else:
                comm_np = np.zeros((len(actor_rows), comm_width, 8), dtype=np.float64)
                mask_np = np.zeros((len(actor_rows), comm_width), dtype=np.bool_)
                for index, comm in enumerate(comms):
                    taken = int(comm.shape[0])
                    if taken == 0:
                        continue
                    comm_np[index, :taken] = comm
                    mask_np[index, :taken] = True
                comm_t = as_tensor(comm_np, device=device)
                comm_mask = torch.as_tensor(mask_np, device=device)
            entity_rows = [np.asarray(row[6], dtype=np.float64).reshape(-1, LOCAL_DIM) for row in actor_rows]
            entity_masks = [np.asarray(row[7], dtype=np.float64).reshape(-1) for row in actor_rows]
            entity_width = max((int(row.shape[0]) for row in entity_rows), default=0)
            if entity_width == 0:
                entities_t = None
                entity_mask_t = None
            else:
                entity_np = np.zeros((len(actor_rows), entity_width, LOCAL_DIM), dtype=np.float64)
                entity_mask_np = np.zeros((len(actor_rows), entity_width), dtype=np.bool_)
                for index, (tokens, mask_row) in enumerate(zip(entity_rows, entity_masks)):
                    taken = min(int(tokens.shape[0]), entity_width)
                    if taken == 0:
                        continue
                    entity_np[index, :taken] = tokens[:taken]
                    if mask_row.size:
                        entity_mask_np[index, :taken] = mask_row[:taken] > 0.5
                    else:
                        entity_mask_np[index, :taken] = True
                entities_t = as_tensor(entity_np, device=device)
                entity_mask_t = torch.as_tensor(entity_mask_np, device=device)
            if bool(np.any(hindsight)):
                # 反転サンプルの行動は元の対数確率と対応しない。更新直前の方策で取り直す。
                index = torch.as_tensor(np.flatnonzero(hindsight), dtype=torch.long, device=device)
                mask = None if comm_mask is None else comm_mask[index]
                ent_mask = None if entity_mask_t is None else entity_mask_t[index]
                ents_batch = None if entities_t is None else entities_t[index]
                with torch.no_grad():
                    fresh, _entropy = policy.evaluate(
                        feat_t[index],
                        comm_t[index],
                        action_t[index],
                        mask,
                        entities=ents_batch,
                        entity_mask=ent_mask,
                    )
                old_t[index] = fresh
            losses = []
            ents = []
            order = np.random.permutation(len(actor_rows))
            for _ in range(config.epochs):
                for start in range(0, len(order), config.minibatch):
                    index = torch.as_tensor(order[start:start + config.minibatch], dtype=torch.long, device=device)
                    mask = None if comm_mask is None else comm_mask[index]
                    ent_mask = None if entity_mask_t is None else entity_mask_t[index]
                    ents_batch = None if entities_t is None else entities_t[index]
                    log_p, ent = policy.evaluate(
                        feat_t[index],
                        comm_t[index],
                        action_t[index],
                        mask,
                        entities=ents_batch,
                        entity_mask=ent_mask,
                    )
                    p_loss = ppo_policy_loss(log_p, old_t[index], adv_t[index], config.clip_eps)
                    loss = p_loss - config.entropy_coef * ent.mean()
                    optim.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 1.0)
                    optim.step()
                    losses.append(float(p_loss.item()))
                    ents.append(float(ent.mean().item()))
            policy_loss = float(np.mean(losses) if losses else 0.0)
            entropy = float(np.mean(ents) if ents else 0.0)

    pooled_returns = np.concatenate(return_chunks) if return_chunks else np.zeros(0, dtype=np.float64)
    return {
        "policy_loss": policy_loss,
        "value_loss": float(np.mean(value_losses) if value_losses else 0.0),
        "entropy": entropy,
        "mean_return": float(np.mean(pooled_returns) if pooled_returns.size else 0.0),
        "samples": float(len(critic_rows)),
        "actor_samples": float(len(actor_rows)),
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
        # バッチ全体がルールならアクターを止める。混在時はステップの train_actor で分ける。
        update_actor = source_mix != "rule"
        return update_macro_ppo(substitute, steps, policy=macro_policy, update_actor=update_actor)
    return {"skipped": 1.0}
