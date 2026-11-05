"""共有バッファを消費する学習ワーカー。

Collector と並列で動かす。BC 必須ゲート付きで curriculum 位相を進め、
最終的に --finetune-cycles 周の P7 ファインチューンへ入る。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from Agents.MyAgent.agent import LearnedSubstitute, MACRO_OUTPUT_DIM, MICRO_OUTPUT_DIM
from Agents.MyAgent.training.curriculum import (
    CurriculumState,
    apply_freeze,
    advance,
    load_curriculum,
    publish_curriculum,
    unfreeze_all,
)
from Agents.MyAgent.training.finetune import configure_finetune, describe_finetune, save_finetune_checkpoint
from Agents.MyAgent.training.hindsight import PERState, expand_with_hindsight
from Agents.MyAgent.training.phase_updates import dispatch_phase_update
from Agents.MyAgent.training.recording import MetricsLogger, TrajectoryBuffer
from Agents.MyAgent.training.rl_policy import StochasticMacroPolicy, StochasticMicroPolicy
from Agents.MyAgent.training.shared_buffer import SharedReplayStore
from Agents.MyAgent.training.vge import TacticalPool


@dataclass
class LearnerConfig:
    store_root: str
    run_dir: str = ""
    rule_fraction: float = 0.2
    batch_episodes: int = 4
    bc_epochs: int = 2
    sleep_s: float = 1.0
    min_episodes_before_train: int = 2
    publish_every: int = 1
    max_updates: int | None = None
    prefer_recent_selfplay: bool = True
    finetune_cycles: int = 0
    finetune_steps_per_phase: int = 10
    require_bc_checkpoint: bool = True
    start_phase: str = "bc"
    lr: float = 1e-3


class LearnerWorker:
    def __init__(self, config: LearnerConfig, substitute: LearnedSubstitute | None = None):
        self.config = config
        self.store = SharedReplayStore(config.store_root)
        self.run_dir = config.run_dir or os.path.join(config.store_root, "learner")
        os.makedirs(self.run_dir, exist_ok=True)
        self.metrics = MetricsLogger(os.path.join(self.run_dir, "metrics.jsonl"))
        self.substitute = substitute or LearnedSubstitute()
        path, version = self.store.latest_checkpoint()
        loaded_bc = False
        if path:
            try:
                blob = torch.load(path, map_location="cpu", weights_only=False)
                self.substitute.load_state_dict(blob["state_dict"])
                self.policy_version = blob.get("policy_version", version)
                loaded_bc = True
            except Exception:
                self.policy_version = "init"
        else:
            self.policy_version = "init"

        existing = load_curriculum(config.store_root)
        if existing is not None:
            self.curriculum = existing
        else:
            self.curriculum = CurriculumState(
                phase=config.start_phase,
                require_bc_checkpoint=config.require_bc_checkpoint,
                bc_ready=loaded_bc and config.start_phase != "bc",
            )
        configure_finetune(
            self.curriculum,
            finetune_cycles=config.finetune_cycles,
            finetune_steps_per_phase=config.finetune_steps_per_phase,
        )
        if loaded_bc:
            self.curriculum.bc_ready = True
        self.updates = self.curriculum.global_updates
        self.micro_policy = StochasticMicroPolicy(self.substitute.micro.net, MICRO_OUTPUT_DIM)
        self.macro_policy = StochasticMacroPolicy(self.substitute.macro.net, MACRO_OUTPUT_DIM)
        self.per = PERState(priorities={})
        pool_path = os.path.join(config.store_root, "tactical_pool.json")
        self.tactical_pool = TacticalPool.load(pool_path)

    def _bc_gate_ok(self) -> bool:
        if not self.curriculum.require_bc_checkpoint:
            return True
        if self.curriculum.phase == "bc":
            return True
        if self.curriculum.bc_ready:
            return True
        path, _ = self.store.latest_checkpoint()
        return path is not None

    def train_once(self) -> dict[str, float]:
        if self.curriculum.phase == "done":
            return {"skipped": 1.0, "done": 1.0}

        if not self._bc_gate_ok():
            self.metrics.log(
                self.curriculum.phase,
                self.updates,
                skipped=1.0,
                reason="bc_checkpoint_required",
            )
            return {"skipped": 1.0, "bc_gate": 1.0}

        total = self.store.count()
        if total < self.config.min_episodes_before_train:
            return {"skipped": 1.0, "buffer": float(total)}

        active = self.curriculum.active_subphase()
        rule_fraction = self.config.rule_fraction
        if active.startswith("p") and active not in ("p0_predictor", "p4b_danger", "bc"):
            # オンポリシー寄り
            if self.config.prefer_recent_selfplay:
                rule_fraction = min(rule_fraction, 0.2)

        episodes = self.store.sample_episodes(
            self.config.batch_episodes,
            rule_fraction=rule_fraction,
        )
        if self.config.prefer_recent_selfplay:
            recent = self.store.list_paths("selfplay")
            if recent:
                newest = self.store.load_episode(recent[-1])
                if all(ep.episode_id != newest.episode_id for ep in episodes):
                    episodes[-1] = newest

        if active == "p6_hindsight":
            episodes = expand_with_hindsight(episodes)

        buffer = TrajectoryBuffer(keep_last=max(32, len(episodes) * 4))
        for episode in episodes:
            buffer.episodes.append(episode)
            self.per.update(episode.episode_id, abs(float((episode.meta or {}).get("td_error", 1.0))))
        steps = buffer.all_steps()

        apply_freeze(self.substitute, self.curriculum.active_trainable())
        source_mix = "rule" if all(ep.source == "rule" for ep in episodes) else "selfplay"
        # P6: rule 比率バッチなら critic のみ
        if active == "p6_hindsight":
            rule_count = sum(1 for ep in episodes if ep.source == "rule")
            if rule_count == len(episodes):
                source_mix = "rule"

        stats = dispatch_phase_update(
            active,
            self.substitute,
            steps,
            source_mix=source_mix,
            micro_policy=self.micro_policy,
            macro_policy=self.macro_policy,
        )
        unfreeze_all(self.substitute)

        prev_phase = self.curriculum.phase
        prev_cycle = self.curriculum.finetune_cycle
        if active == "bc":
            self.curriculum.bc_ready = True
        self.curriculum = advance(self.curriculum)
        self.updates = self.curriculum.global_updates

        version_tag = active
        if self.curriculum.phase == "p7" or prev_phase == "p7":
            version_tag = f"ft{self.curriculum.finetune_cycle}-{active}"
        self.policy_version = f"u{self.updates}-{version_tag}-{int(time.time())}"

        if self.updates % max(self.config.publish_every, 1) == 0:
            self.store.publish_checkpoint(self.substitute.state_dict(), self.policy_version)
        # ファインチューン周の区切りで別名保存
        if prev_phase == "p7" and self.curriculum.finetune_cycle > prev_cycle:
            save_finetune_checkpoint(self.store, self.substitute, prev_cycle)

        publish_curriculum(self.config.store_root, self.curriculum)
        payload = {
            **{k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in stats.items()},
            "buffer": float(total),
            "rule": float(self.store.count("rule")),
            "selfplay": float(self.store.count("selfplay")),
            "policy_version": self.policy_version,
            "phase": self.curriculum.phase,
            "active_subphase": active,
            **describe_finetune(self.curriculum),
        }
        # metrics はスカラー中心（phase は位置引数に渡すので kwargs から除く）
        flat = {
            k: v
            for k, v in payload.items()
            if isinstance(v, (int, float, str, bool)) or v is None
        }
        phase_name = str(flat.pop("phase", active))
        self.metrics.log(phase_name, self.updates, **flat)
        return {k: float(v) for k, v in flat.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}

    def run(self, max_updates: int | None = None) -> None:
        limit = self.config.max_updates if max_updates is None else max_updates
        while True:
            stats = self.train_once()
            if self.curriculum.phase == "done":
                break
            if limit is not None and self.updates >= limit:
                break
            if stats.get("skipped"):
                time.sleep(self.config.sleep_s)
            else:
                time.sleep(0.05)
