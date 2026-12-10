"""ルールベース教師への模倣学習ウォームアップ。"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from Agents.MyAgent.agent import (
    LOCAL_DIM,
    LearnedSubstitute,
    ObservationHistory,
    RuleBasedConfig,
    build_entity_tokens,
    build_learned_pipeline,
    build_rule_based_pipeline,
    danger_features,
    danger_scalars,
    encode_history,
    encode_history_sequence,
    entity_local,
    macro_features,
    macro_imitation_loss,
    micro_features,
    micro_imitation_loss,
    parse_step,
    step_dim,
)
from Agents.MyAgent.training.outcomes import attach_future
from Agents.MyAgent.training.recording import TrajectoryBuffer, serialize_pipeline_step


def _prediction_placeholders(latest):
    rows = [
        ("ownship", latest.ownship.entity_id, latest.ownship.position, latest.ownship.velocity),
    ]
    for ally in latest.allies:
        rows.append(("ally", ally.entity_id, ally.position, ally.velocity))
    for enemy in latest.enemies:
        rows.append(("enemy", enemy.entity_id, enemy.position, enemy.velocity))
    for missile in latest.enemy_missiles:
        rows.append(("enemy_missile", missile.entity_id, missile.position, missile.velocity))
    for missile in latest.friend_missiles:
        rows.append(("friend_missile", missile.entity_id, missile.position, missile.velocity))
    return rows


def attach_bc_features(history: ObservationHistory, teacher_step, ally_comms=()) -> dict[str, np.ndarray]:
    observation = history.latest
    placeholders = _prediction_placeholders(observation)
    if placeholders:
        local = np.stack([
            entity_local(kind, position, velocity, observation.ownship)
            for kind, _entity_id, position, velocity in placeholders
        ])
    else:
        local = np.zeros((0, LOCAL_DIM), dtype=np.float64)
    danger_feat = danger_features(
        history,
        teacher_step.prediction,
        teacher_step.threat,
        teacher_step.danger.aggressiveness_scalar,
    )
    grid = np.asarray([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
    macro_feat = macro_features(
        history,
        teacher_step.prediction,
        teacher_step.threat,
        teacher_step.weapon_count,
        teacher_step.danger_batch,
        teacher_step.feedback_in,
        grid,
    )
    micro_feat = micro_features(
        observation,
        teacher_step.prediction,
        teacher_step.danger,
        teacher_step.macro.command,
    )
    if ally_comms:
        comms = np.stack([comm.values for comm in ally_comms])
    else:
        comms = np.zeros((0, 8), dtype=np.float64)
    tokens, mask = build_entity_tokens(observation)
    history_seq = encode_history_sequence(history)
    return {
        "history": encode_history(history),
        "local": local.reshape(-1),
        "danger": danger_feat,
        "danger_scalars": danger_scalars(
            teacher_step.prediction,
            teacher_step.threat,
            teacher_step.danger.aggressiveness_scalar,
            observation,
        ),
        "entity_tokens": tokens.reshape(-1),
        "entity_mask": mask.astype(np.float64),
        "macro": macro_feat,
        "macro_comms": comms.reshape(-1),
        "micro": micro_feat,
        "history_seq": history_seq.reshape(-1),
        "history_seq_len": np.array([float(history_seq.shape[0])], dtype=np.float64),
        "step_width": np.array([float(step_dim())], dtype=np.float64),
    }


class BehaviorCloningTrainer:
    """ルールパイプラインを教師に、学習スロットを MSE で合わせる。"""

    def __init__(
        self,
        substitute: LearnedSubstitute | None = None,
        config: RuleBasedConfig | None = None,
        lr: float = 1e-3,
    ):
        self.config = config or RuleBasedConfig()
        self.substitute = substitute or LearnedSubstitute(self.config)
        self.learner = build_learned_pipeline(substitute=self.substitute)
        self.teacher = build_rule_based_pipeline(self.config)
        self.optim = torch.optim.Adam(self.substitute.parameters(), lr=lr)

    def _device(self) -> torch.device:
        return self.substitute.parameters()[0].device

    def _f32(self, value) -> torch.Tensor:
        tensor = torch.as_tensor(np.asarray(value, dtype=np.float64), dtype=torch.float32)
        device = self._device()
        return tensor if tensor.device == device else tensor.to(device)

    def fit_steps(self, steps, epochs: int = 1, batch_size: int = 32) -> dict[str, float]:
        usable = [step for step in steps if step.teacher is not None and step.features]
        if not usable:
            return {"bc_loss": 0.0, "samples": 0.0}
        losses = []
        for _ in range(max(int(epochs), 1)):
            order = np.random.permutation(len(usable))
            for start in range(0, len(usable), batch_size):
                batch_steps = [usable[int(index)] for index in order[start:start + batch_size]]
                loss = self._batch_loss(batch_steps)
                if float(loss.detach().item()) == 0.0 and not loss.requires_grad:
                    continue
                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.substitute.parameters(), 1.0)
                self.optim.step()
                losses.append(float(loss.item()))
        return {"bc_loss": float(np.mean(losses) if losses else 0.0), "samples": float(len(usable))}

    def _batch_loss(self, steps) -> torch.Tensor:
        total = None
        count = 0
        for step in steps:
            teacher = step.teacher
            feats = step.features or {}
            if "history" in feats and "local" in feats and "prediction" in teacher:
                history_t = self._f32(feats["history"])
                local = np.asarray(feats["local"], dtype=np.float64)
                if local.size == 0:
                    continue
                local_t = self._f32(local.reshape(-1, LOCAL_DIM))
                pred = self.substitute.predictor.net(history_t, local_t)
                target = self._f32(teacher["prediction"])
                target = target.reshape_as(pred)
                piece = torch.mean((pred - target) ** 2)
                total = piece if total is None else total + piece
                count += 1
            if "danger" in feats and "danger" in teacher:
                flat = self._f32(feats["danger"])
                tokens = feats.get("entity_tokens")
                mask = feats.get("entity_mask")
                scalars = feats.get("danger_scalars")
                kwargs = {"features": flat}
                if tokens is not None and np.asarray(tokens).size:
                    tok = np.asarray(tokens, dtype=np.float64).reshape(-1, LOCAL_DIM)
                    kwargs["tokens"] = self._f32(tok)
                    if mask is not None:
                        kwargs["mask"] = torch.as_tensor(np.asarray(mask, dtype=np.float64) > 0.5, device=self._device())
                    if scalars is not None:
                        kwargs["scalars"] = self._f32(scalars)
                danger = self.substitute.danger_model.net(**kwargs)
                target = self._f32(teacher["danger"])
                target = target.reshape_as(danger)
                piece = torch.mean((danger - target) ** 2)
                total = piece if total is None else total + piece
                count += 1
            if "macro" in feats and "macro" in teacher:
                comms = np.asarray(feats.get("macro_comms", np.zeros(0)), dtype=np.float64)
                if comms.size == 0:
                    comms_t = torch.zeros((0, 8), dtype=torch.float32, device=self._device())
                else:
                    comms_t = self._f32(comms.reshape(-1, 8))
                entities = None
                entity_mask = None
                tokens = feats.get("entity_tokens")
                if tokens is not None and np.asarray(tokens).size:
                    entities = self._f32(np.asarray(tokens, dtype=np.float64).reshape(-1, LOCAL_DIM))
                    mask = feats.get("entity_mask")
                    if mask is not None:
                        entity_mask = torch.as_tensor(np.asarray(mask, dtype=np.float64) > 0.5, device=self._device())
                macro = self.substitute.macro.net(
                    self._f32(feats["macro"]),
                    comms_t,
                    entities=entities,
                    entity_mask=entity_mask,
                )
                target = self._f32(teacher["macro"])
                target = target.reshape_as(macro)
                piece = macro_imitation_loss(macro, target)
                total = piece if total is None else total + piece
                count += 1
            if "micro" in feats and "micro" in teacher:
                micro_feat = self._f32(feats["micro"])
                history_seq = None
                seq = feats.get("history_seq")
                seq_len = feats.get("history_seq_len")
                width = feats.get("step_width")
                if seq is not None and seq_len is not None and width is not None:
                    length = int(np.asarray(seq_len).reshape(-1)[0])
                    width_i = int(np.asarray(width).reshape(-1)[0])
                    if length > 0 and width_i > 0:
                        history_seq = self._f32(np.asarray(seq, dtype=np.float64).reshape(length, width_i))
                micro = self.substitute.micro.net(micro_feat, history_seq)
                target = self._f32(teacher["micro"])
                target = target.reshape_as(micro)
                piece = micro_imitation_loss(micro, target)
                total = piece if total is None else total + piece
                count += 1
        if total is None or count == 0:
            return torch.zeros(())
        return total / float(count)


def collect_bc_episode_with_features(
    trainer: BehaviorCloningTrainer,
    frames: list[dict],
    buffer: TrajectoryBuffer,
    episode_id: str,
):
    episode = buffer.start_episode(episode_id, phase="bc", source="rule", policy_version="teacher")
    history_steps = []
    trainer.teacher.reset()
    trainer.learner.reset()
    for frame in frames:
        history_steps.append(parse_step(frame))
        history = ObservationHistory(tuple(history_steps[-8:]))
        teacher_step = trainer.teacher.step(history)
        learner_step = trainer.learner.step(history)
        features = attach_bc_features(history, teacher_step)
        record = serialize_pipeline_step(learner_step, teacher=teacher_step, features=features)
        episode.append(record)
    for index in range(len(history_steps) - 1):
        attach_future(episode.steps[index], history_steps[index], history_steps[index + 1])
    return episode
