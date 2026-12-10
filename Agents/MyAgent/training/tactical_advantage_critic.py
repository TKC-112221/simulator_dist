"""戦術初期局面から、対称損失だけでクリティックに優勢を教える経路。

既存の非対称チャンク更新（update_macro_ppo のオフポリシー分岐）とは独立したクラス。
試合終端の疎な team_reward には依存せず、局面カタログの aggressiveness を
開幕価値の教師にする。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from Agents.MyAgent.agent import (
    LearnedSubstitute,
    ObservationHistory,
    build_rule_based_pipeline,
    parse_step,
)
from Agents.MyAgent.training.bc import attach_bc_features
from Agents.MyAgent.training.curriculum import apply_freeze, unfreeze_all
from Agents.MyAgent.training.phase_updates import _adam, _critic_vector, _param_device
from Agents.MyAgent.training.tactical_situations import frames_from_situation, tactical_situations


@dataclass
class TacticalAdvantageCriticConfig:
    batch_situations: int = 8
    frame_length: int = 3
    lr: float = 1e-4
    epochs: int = 1
    # True なら点対称側（劣勢側）も -aggressiveness で同時に教える。
    include_mirror: bool = True


class TacticalAdvantageCriticTrainer:
    """戦術初期化エピソード専用の対称クリティック更新。"""

    def __init__(
        self,
        substitute: LearnedSubstitute,
        config: TacticalAdvantageCriticConfig | None = None,
    ):
        self.substitute = substitute
        self.config = config or TacticalAdvantageCriticConfig()
        self._pipeline = None
        self._situations = None

    def advantage_target(self, scenario: dict) -> float:
        """カタログの攻撃性を [-1, 1] の開幕価値ラベルにする。"""
        try:
            value = float(scenario.get("aggressiveness"))
        except (TypeError, ValueError):
            value = 0.0
        return float(np.clip(value, -1.0, 1.0))

    def update(self, rng=None) -> dict[str, float]:
        """局面を抽選し、対称 MSE でクリティックだけを更新する。"""
        if self.config.batch_situations <= 0:
            return {}
        rows = self.build_batch(rng=rng)
        return self.fit_rows(rows)

    def build_batch(self, rng=None) -> list[tuple[np.ndarray, float, dict]]:
        rng = rng or np.random.default_rng()
        situations = self._catalog()
        if not situations:
            return []
        count = min(int(self.config.batch_situations), len(situations))
        chosen = rng.choice(len(situations), size=count, replace=len(situations) < count)
        rows: list[tuple[np.ndarray, float, dict]] = []
        for index in np.asarray(chosen).reshape(-1):
            scenario = situations[int(index)]
            target = self.advantage_target(scenario)
            rows.extend(self._rows_for_scenario(scenario, target, mirror=False))
            if self.config.include_mirror:
                rows.extend(self._rows_for_scenario(scenario, -target, mirror=True))
        return rows

    def fit_rows(self, rows: list[tuple[np.ndarray, float, dict]]) -> dict[str, float]:
        if not rows:
            return {
                "tactical_advantage_loss": 0.0,
                "tactical_advantage_samples": 0.0,
                "tactical_advantage_target_mean": 0.0,
            }
        apply_freeze(self.substitute, {"critic"})
        try:
            device = _param_device(self.substitute.critic.net)
            feats = torch.stack([_critic_vector(self.substitute, feat).to(device) for feat, _target, _meta in rows])
            targets = torch.tensor([target for _feat, target, _meta in rows], dtype=torch.float32, device=device)
            params = list(self.substitute.critic.parameters())
            optim = _adam(params, self.config.lr)
            losses = []
            if optim is None:
                return {
                    "tactical_advantage_loss": 0.0,
                    "tactical_advantage_samples": float(len(rows)),
                    "tactical_advantage_target_mean": float(targets.mean().item()),
                }
            for _ in range(max(int(self.config.epochs), 1)):
                order = np.random.permutation(len(rows))
                for start in range(0, len(order), 64):
                    index = torch.as_tensor(order[start:start + 64], dtype=torch.long, device=device)
                    value = self.substitute.critic.net(feats[index]).reshape(-1)
                    # 対称損失: 過大評価も過小評価も同じだけ罰する。
                    residual = targets[index] - value
                    loss = torch.mean(residual ** 2)
                    optim.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 1.0)
                    optim.step()
                    losses.append(float(loss.item()))
            return {
                "tactical_advantage_loss": float(np.mean(losses) if losses else 0.0),
                "tactical_advantage_samples": float(len(rows)),
                "tactical_advantage_target_mean": float(targets.mean().item()),
            }
        finally:
            unfreeze_all(self.substitute)

    def _catalog(self) -> list[dict]:
        if self._situations is None:
            self._situations = list(tactical_situations())
        return self._situations

    def _pipeline_cached(self):
        if self._pipeline is None:
            self._pipeline = build_rule_based_pipeline()
        return self._pipeline

    def _rows_for_scenario(
        self,
        scenario: dict,
        target: float,
        *,
        mirror: bool,
    ) -> list[tuple[np.ndarray, float, dict]]:
        frames = frames_from_situation(
            scenario,
            length=self.config.frame_length,
            own_slot="Fighter4",
        )
        if not frames:
            return []
        if mirror:
            frames = [_mirror_frame(frame) for frame in frames]
        pipeline = self._pipeline_cached()
        history_frames = []
        rows = []
        for frame in frames:
            history_frames.append(frame)
            history = ObservationHistory(tuple(parse_step(item) for item in history_frames))
            step = pipeline.step(history)
            features = attach_bc_features(history, step)
            macro = features.get("macro")
            if macro is None:
                continue
            rows.append(
                (
                    np.asarray(macro, dtype=np.float64),
                    float(target),
                    {
                        "situation": str(scenario.get("name") or ""),
                        "category": str(scenario.get("category") or ""),
                        "mirror": bool(mirror),
                        "target": float(target),
                    },
                )
            )
        return rows


def _mirror_frame(frame: dict) -> dict:
    """自陣と敵陣を入れ替え、劣勢側視点の開幕観測にする。"""
    own = frame["ownship"]
    enemies = list(frame.get("enemies") or [])
    if not enemies:
        return frame
    lead = enemies[0]
    mirrored_enemies = []
    for ally in frame.get("allies") or []:
        mirrored_enemies.append(
            {
                "id": f"bandit-{ally['id']}",
                "position": list(ally["position"]),
                "velocity": list(ally["velocity"]),
                "alive": bool(ally.get("alive", True)),
            }
        )
    mirrored_enemies.append(
        {
            "id": f"bandit-{own['id']}",
            "position": list(own["position"]),
            "velocity": list(own["velocity"]),
            "alive": bool(own.get("alive", True)),
        }
    )
    new_own = {
        **own,
        "id": lead.get("id", "Fighter1"),
        "team": "Red",
        "position": list(lead["position"]),
        "velocity": list(lead["velocity"]),
        "forward": list(lead["velocity"]),
        "altitude": abs(float(lead["position"][2])),
    }
    new_allies = []
    for enemy in enemies[1:]:
        new_allies.append(
            {
                "id": enemy.get("id", "ally"),
                "position": list(enemy["position"]),
                "velocity": list(enemy["velocity"]),
                "alive": bool(enemy.get("alive", True)),
            }
        )
    return {
        **frame,
        "ownship": new_own,
        "allies": new_allies,
        "enemies": mirrored_enemies,
        "team_forward": [-float(v) for v in frame.get("team_forward") or [0.0, 1.0, 0.0]],
    }
