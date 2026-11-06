"""共有バッファを消費する学習ワーカー。

Collector と並列で動かす。BC 必須ゲート付きで curriculum 位相を進め、
最終的に --finetune-cycles 周の P7 ファインチューンへ入る。
"""

from __future__ import annotations

import json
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
from Agents.MyAgent.training.hindsight import PERState
from Agents.MyAgent.training.phase_updates import dispatch_phase_update
from Agents.MyAgent.training.recording import MetricsLogger, TrajectoryBuffer
from Agents.MyAgent.training.rl_policy import StochasticMacroPolicy, StochasticMicroPolicy
from Agents.MyAgent.training.shared_buffer import SharedReplayStore
from Agents.MyAgent.training.vge import TacticalPool


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_tree(item) for item in value)
    return value


@dataclass
class LearnerConfig:
    store_root: str
    run_dir: str = ""
    rule_fraction: float = 0.2
    batch_episodes: int = 32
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
        self._last_wait_log = 0.0
        self.metrics.log("learner", 0, event="starting")
        print("learner event=starting", flush=True)
        self.substitute = substitute or LearnedSubstitute()
        path, version = self.store.latest_checkpoint()
        loaded_bc = False
        loaded_std = None
        if path:
            try:
                blob = torch.load(path, map_location="cpu", weights_only=False)
                self.substitute.load_state_dict(blob["state_dict"])
                self.policy_version = blob.get("policy_version", version)
                loaded_std = blob.get("policy_std")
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
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.substitute.to(self.device)
        self.micro_policy = StochasticMicroPolicy(self.substitute.micro.net, MICRO_OUTPUT_DIM)
        self.macro_policy = StochasticMacroPolicy(self.substitute.macro.net, MACRO_OUTPUT_DIM)
        self.micro_policy.to(self.device)
        self.macro_policy.to(self.device)
        self._load_policy_std(loaded_std)
        self.per = PERState(priorities={})
        pool_path = os.path.join(config.store_root, "tactical_pool.json")
        self.tactical_pool = TacticalPool.load(pool_path)
        self._note(
            "ready",
            device=str(self.device),
            buffer=float(self.store.count()),
            rule=float(self.store.count("rule")),
            selfplay=float(self.store.count("selfplay")),
        )

    def _note(self, event: str, **metrics) -> None:
        """更新完了を待たず、起動・待機・読み込みを metrics.jsonl と標準出力へ出す。"""
        phase = self.curriculum.phase if getattr(self, "curriculum", None) is not None else "learner"
        step = int(getattr(self, "updates", 0))
        self.metrics.log(phase, step, event=event, **metrics)
        detail = " ".join(f"{key}={value}" for key, value in metrics.items())
        print(f"learner event={event} step={step} phase={phase} {detail}".rstrip(), flush=True)

    def _policy_std_payload(self) -> dict:
        return {
            "micro": self.micro_policy.head.log_std.detach().cpu().tolist(),
            "macro": self.macro_policy.head.log_std.detach().cpu().tolist(),
        }

    def _load_policy_std(self, payload) -> None:
        if not isinstance(payload, dict):
            return
        for name, policy in (("micro", self.micro_policy), ("macro", self.macro_policy)):
            values = payload.get(name)
            if values is None:
                continue
            tensor = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
            if tensor.numel() == policy.head.log_std.numel():
                policy.head.log_std.data.copy_(tensor)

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
            self._note("done")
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
            now = time.time()
            if now - self._last_wait_log >= 5.0:
                self._last_wait_log = now
                self._note("waiting", buffer=float(total), need=float(self.config.min_episodes_before_train))
            return {"skipped": 1.0, "buffer": float(total)}

        active = self.curriculum.active_subphase()
        rule_fraction = self.config.rule_fraction
        if active.startswith("p") and active not in ("p0_predictor", "p4b_danger", "bc"):
            # オンポリシー寄り
            if self.config.prefer_recent_selfplay:
                rule_fraction = min(rule_fraction, 0.2)

        self._note(
            "load_begin",
            buffer=float(total),
            rule=float(self.store.count("rule")),
            selfplay=float(self.store.count("selfplay")),
            batch=float(self.config.batch_episodes),
            active_subphase=active,
        )
        episodes = self.store.sample_episodes(
            self.config.batch_episodes,
            rule_fraction=rule_fraction,
        )
        if self.config.prefer_recent_selfplay:
            recent = self.store.list_paths("selfplay")
            if recent:
                try:
                    newest = self.store.load_episode(recent[-1])
                except (FileNotFoundError, json.JSONDecodeError):
                    newest = None
                if newest is not None and all(ep.episode_id != newest.episode_id for ep in episodes):
                    if episodes:
                        episodes[-1] = newest
                    else:
                        episodes.append(newest)
        if not episodes:
            self._note("skipped_missing", buffer=float(total))
            return {"skipped": 1.0, "buffer": float(total)}

        # 幾何反転は姿勢だけを回し特徴が元の座標系のままなので、揃うまで学習に入れない。
        buffer = TrajectoryBuffer(keep_last=max(32, len(episodes) * 4))
        for episode in episodes:
            buffer.episodes.append(episode)
            self.per.update(episode.episode_id, abs(float((episode.meta or {}).get("td_error", 1.0))))
        steps = buffer.all_steps()
        self._note("update_begin", episodes=float(len(episodes)), steps=float(len(steps)), active_subphase=active)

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
            self.store.publish_checkpoint(
                _cpu_tree(self.substitute.state_dict()),
                self.policy_version,
                extra={"policy_std": self._policy_std_payload()},
            )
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
        self.metrics.log(phase_name, self.updates, event="updated", **flat)
        loss = next(
            (flat[key] for key in ("bc_loss", "pred_loss", "danger_loss", "policy_loss") if key in flat),
            None,
        )
        print(
            f"learner event=updated step={self.updates} phase={phase_name} active={active} loss={loss}",
            flush=True,
        )
        return {k: float(v) for k, v in flat.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}

    def run(self, max_updates: int | None = None) -> None:
        limit = self.config.max_updates if max_updates is None else max_updates
        while True:
            try:
                stats = self.train_once()
            except Exception as exc:
                self._note("error", error=f"{type(exc).__name__}: {exc}")
                raise
            if self.curriculum.phase == "done":
                break
            if limit is not None and self.updates >= limit:
                break
            if stats.get("skipped"):
                time.sleep(self.config.sleep_s)
