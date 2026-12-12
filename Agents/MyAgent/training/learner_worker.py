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
    apply_micro_follow_gate,
    consider_progress,
    load_curriculum,
    phase_progress_cap,
    publish_curriculum,
    stage_metric,
    unfreeze_all,
)
from Agents.MyAgent.training.finetune import configure_finetune, describe_finetune, save_finetune_checkpoint
from Agents.MyAgent.training.hindsight import PERState, prepare_phase6_batch
from Agents.MyAgent.training.phase_updates import dispatch_phase_update, update_macro_ppo
from Agents.MyAgent.training.recording import MetricsLogger, TrajectoryBuffer
from Agents.MyAgent.training.rl_policy import StochasticMacroPolicy, StochasticMicroPolicy
from Agents.MyAgent.training.shared_buffer import OversizedEpisode, SharedReplayStore, _subsample_steps
from Agents.MyAgent.training.vge import TacticalPool


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_tree(item) for item in value)
    return value


def _rule_league_outcome(episode) -> bool:
    """勝敗が付いたルール同士の試合だけを、平行クリティックの教師にする。"""
    meta = episode.meta or {}
    if str(meta.get("collector") or "") == "doctrine-library":
        return False
    if meta.get("winner") or isinstance(meta.get("scores"), dict):
        return True
    for step in episode.steps:
        events = step.events or {}
        try:
            reward = abs(float(events.get("team_reward", 0.0) or 0.0))
        except (TypeError, ValueError):
            reward = 0.0
        if events.get("done") or reward > 0.0:
            return True
    return False


@dataclass
class LearnerConfig:
    store_root: str
    run_dir: str = ""
    rule_fraction: float = 0.2
    batch_episodes: int = 32
    bc_epochs: int = 2
    sleep_s: float = 1.0
    min_episodes_before_train: int = 2
    # 何更新ごとに versioned .pt を残すか。1 だと Bind mount がすぐ飽和する。
    publish_every: int = 10
    max_updates: int | None = None
    prefer_recent_selfplay: bool = True
    finetune_cycles: int = 0
    finetune_steps_per_phase: int = 10
    require_bc_checkpoint: bool = True
    start_phase: str = "bc"
    lr: float = 1e-3
    # progress: 指標が頭打ちなら次ステージ。count: 更新回数。
    advance_mode: str = "progress"
    progress_patience: int = 5
    progress_min_updates: int = 10
    progress_relative_tol: float = 0.02
    progress_abs_tol: float = 1e-3
    progress_max_updates: int = 0
    # P0 以降、ルール対戦だけでクリティックを追加更新する件数。0 で止める。
    critic_batch_episodes: int = 2
    # 戦術初期局面の対称クリティック更新。>0 なら非対称の平行更新よりこちらを優先する。
    tactical_advantage_batch: int = 8
    # 1 更新あたりの生ステップ上限（hindsight 展開前）。巨大試合の OOM 回避。
    max_train_steps: int = 384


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
        from Agents.MyAgent.training.tactical_advantage_critic import (
            TacticalAdvantageCriticConfig,
            TacticalAdvantageCriticTrainer,
        )

        self.tactical_advantage_critic = TacticalAdvantageCriticTrainer(
            self.substitute,
            TacticalAdvantageCriticConfig(batch_situations=int(config.tactical_advantage_batch)),
        )
        self.store.begin_training_run()
        path, version = self.store.latest_checkpoint()
        loaded_bc = False
        loaded_std = None
        self._resumed_from = ""
        if path:
            try:
                blob = torch.load(path, map_location="cpu", weights_only=False)
                self.substitute.load_state_dict(blob["state_dict"])
                self.policy_version = blob.get("policy_version", version)
                loaded_std = blob.get("policy_std")
                loaded_bc = True
                self._resumed_from = path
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
        # 収集側は curriculum.json が無いとマクロ位相でもルール戦に落とす。
        publish_curriculum(self.config.store_root, self.curriculum)
        self.updates = self.curriculum.global_updates
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.substitute.to(self.device)
        self.micro_policy = StochasticMicroPolicy(self.substitute.micro.net, MICRO_OUTPUT_DIM)
        self.macro_policy = StochasticMacroPolicy(self.substitute.macro.net, MACRO_OUTPUT_DIM)
        self.micro_policy.to(self.device)
        self.macro_policy.to(self.device)
        self._load_policy_std(loaded_std)
        start_path = self.store.snapshot_run(
            "start",
            _cpu_tree(self.substitute.state_dict()),
            self.policy_version,
            extra={"policy_std": self._policy_std_payload(), "resumed_from": self._resumed_from},
        )
        self.per = PERState(priorities={})
        pool_path = os.path.join(config.store_root, "tactical_pool.json")
        self.tactical_pool = TacticalPool.load(pool_path)
        self._note(
            "resumed" if self._resumed_from else "fresh",
            device=str(self.device),
            version=self.policy_version,
            run=self.store.training_run_id,
            checkpoint=self._resumed_from,
            start=start_path,
        )
        self._note(
            "ready",
            device=str(self.device),
            buffer=float(self.store.count()),
            rule=float(self.store.count("rule")),
            selfplay=float(self.store.count("selfplay")),
            run=self.store.training_run_id,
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

    def _actor_starved(self, active: str, stats: dict) -> bool:
        if active in ("p5_macro", "p6_hindsight") and float(stats.get("actor_samples", 0.0)) <= 0.0:
            return True
        if active in ("p1_micro", "p2_micro", "p3_micro", "p4_micro") and float(stats.get("samples", 0.0)) <= 0.0:
            return True
        return False

    def _at_phase_cap(self) -> bool:
        """この更新でステージの回数上限に達するか。advance は呼び出し後に回数を足す。"""
        if self.config.advance_mode == "progress" and self.curriculum.phase_budgets is None:
            cap = phase_progress_cap(self.curriculum, self.config.progress_max_updates)
        else:
            cap = self.curriculum.updates_budget()
        return self.curriculum.phase_updates + 1 >= max(int(cap), 1)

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
        if active == "bc":
            # 模倣ではドクトリン側を全部使う。戦術そのものを先に覚える。
            rule_fraction = 1.0
        actor_phases = {
            "p1_micro",
            "p2_micro",
            "p3_micro",
            "p4_micro",
            "p5_macro",
            "p6_hindsight",
        }
        if active in actor_phases:
            # オンポリシー寄り。log_prob の無いルール教師はアクター更新に使わない。
            rule_fraction = 0.0
            selfplay_n = self.store.count("selfplay")
            if selfplay_n <= 0 and active in ("p5_macro", "p1_micro", "p2_micro", "p3_micro", "p4_micro"):
                self._note("waiting_selfplay", buffer=float(total), selfplay=0.0, active_subphase=active)
                return {"skipped": 1.0, "waiting_selfplay": 1.0, "buffer": float(total)}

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
                except (FileNotFoundError, json.JSONDecodeError, OversizedEpisode, OSError, MemoryError):
                    newest = None
                if newest is not None and all(ep.episode_id != newest.episode_id for ep in episodes):
                    if episodes:
                        episodes[-1] = newest
                    else:
                        episodes.append(newest)
        if not episodes:
            self._note("skipped_missing", buffer=float(total))
            return {"skipped": 1.0, "buffer": float(total)}

        step_cap = int(self.config.max_train_steps)
        if step_cap > 0:
            for episode in episodes:
                if len(episode.steps) > step_cap:
                    episode.steps = _subsample_steps(list(episode.steps), step_cap)

        hindsight_extra = 0.0
        if active == "p6_hindsight":
            before = len(episodes)
            episodes = prepare_phase6_batch(episodes)
            hindsight_extra = float(len(episodes) - before)

        buffer = TrajectoryBuffer(keep_last=max(32, len(episodes) * 4))
        for episode in episodes:
            self.per.update(
                episode.episode_id,
                float((episode.meta or {}).get("td_error", 1.0)),
                offpolicy=episode.source == "rule",
            )
        ids = [episode.episode_id for episode in episodes]
        order, weights = self.per.resample(ids)
        episodes = [episodes[index] for index in order]
        for episode, weight in zip(episodes, weights):
            for step in episode.steps:
                step.events["is_weight"] = float(weight)
            buffer.episodes.append(episode)
        steps = buffer.all_steps()
        self._note(
            "update_begin",
            episodes=float(len(episodes)),
            steps=float(len(steps)),
            hindsight=hindsight_extra,
            active_subphase=active,
        )

        apply_freeze(self.substitute, self.curriculum.active_trainable())
        source_mix = "rule" if all(ep.source == "rule" for ep in episodes) else "selfplay"
        # P6: ルール軌跡（反転を含む）はクリティックのみ。自己対戦はアクターも更新する。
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
        if active == "p6_hindsight":
            stats["hindsight_episodes"] = hindsight_extra
        unfreeze_all(self.substitute)
        critic_parallel = self._advantage_critic_update()

        prev_phase = self.curriculum.phase
        prev_sub = self.curriculum.finetune_sub_index
        prev_cycle = self.curriculum.finetune_cycle
        if active == "bc":
            self.curriculum.bc_ready = True
        ready = None
        reason = "budget"
        metric_value = None
        if self.config.advance_mode == "progress" and self.curriculum.phase_budgets is None:
            metric_value, higher = stage_metric(active, stats)
            ready, reason = consider_progress(
                self.curriculum,
                metric_value,
                higher=higher,
                patience=self.config.progress_patience,
                min_updates=self.config.progress_min_updates,
                relative_tol=self.config.progress_relative_tol,
                abs_tol=self.config.progress_abs_tol,
                max_updates=phase_progress_cap(self.curriculum, self.config.progress_max_updates),
            )
        # log_prob が無い更新では位相を進めない。ただしステージ上限では待たずに進む。
        # 上限が無いと、見本だけのバッファで p5 以降が永久に止まる。
        if self._actor_starved(active, stats) and not self._at_phase_cap():
            ready = False
            reason = "waiting_actor_samples"
        if active in ("p0_predictor", "p4b_danger") and float(stats.get("samples", 0.0)) <= 0.0 and not self._at_phase_cap():
            ready = False
            reason = "waiting_labels"
        ready, reason = apply_micro_follow_gate(
            active,
            stats,
            ready,
            reason,
            phase_updates=self.curriculum.phase_updates,
            budget=self.curriculum.updates_budget(),
            cap=phase_progress_cap(self.curriculum, self.config.progress_max_updates),
        )
        self.curriculum = advance(self.curriculum, ready=ready)
        self.updates = self.curriculum.global_updates
        advanced = (
            self.curriculum.phase != prev_phase
            or self.curriculum.finetune_sub_index != prev_sub
            or self.curriculum.finetune_cycle != prev_cycle
        )

        version_tag = active
        if self.curriculum.phase == "p7" or prev_phase == "p7":
            version_tag = f"ft{self.curriculum.finetune_cycle}-{active}"
        self.policy_version = f"u{self.updates}-{version_tag}-{int(time.time())}"

        if self.updates == 1 or self.updates % max(self.config.publish_every, 1) == 0:
            try:
                self.store.publish_checkpoint(
                    _cpu_tree(self.substitute.state_dict()),
                    self.policy_version,
                    extra={"policy_std": self._policy_std_payload()},
                )
            except Exception as exc:
                # bind mount の一時的な書込失敗で学習ループを落とさない。
                self._note("checkpoint_error", error=f"{type(exc).__name__}: {exc}")
                print(
                    f"learner event=checkpoint_error step={self.updates} error={type(exc).__name__}: {exc}",
                    flush=True,
                )
        # ファインチューン周の区切りで別名保存
        if prev_phase == "p7" and self.curriculum.finetune_cycle > prev_cycle:
            try:
                save_finetune_checkpoint(self.store, self.substitute, prev_cycle)
            except Exception as exc:
                self._note("finetune_checkpoint_error", error=f"{type(exc).__name__}: {exc}")

        publish_curriculum(self.config.store_root, self.curriculum)
        payload = {
            **{k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in stats.items()},
            "buffer": float(total),
            "rule": float(self.store.count("rule")),
            "selfplay": float(self.store.count("selfplay")),
            "policy_version": self.policy_version,
            "phase": self.curriculum.phase,
            "active_subphase": active,
            "advance_reason": reason,
            "advanced": advanced,
            **describe_finetune(self.curriculum),
            **critic_parallel,
        }
        if metric_value is not None:
            payload["stage_metric"] = float(metric_value)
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
            f"learner event=updated step={self.updates} phase={phase_name} active={active} "
            f"loss={loss} advance={reason} metric={metric_value} "
            f"critic_samples={flat.get('tactical_advantage_samples', flat.get('critic_parallel_samples', 0))}",
            flush=True,
        )
        if advanced:
            print(
                f"learner event=stage step={self.updates} from={active} to={self.curriculum.active_subphase()} "
                f"reason={reason}",
                flush=True,
            )
        return {k: float(v) for k, v in flat.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}

    def _advantage_critic_update(self) -> dict[str, float]:
        """クリティック追加更新。既定は戦術局面の対称経路、無効時のみ旧非対称平行更新。"""
        if int(self.config.tactical_advantage_batch) > 0:
            self.tactical_advantage_critic.config.batch_situations = int(self.config.tactical_advantage_batch)
            return self.tactical_advantage_critic.update()
        return self._parallel_critic_update()

    def _parallel_critic_update(self) -> dict[str, float]:
        """P0 以降、ドクトリン同士の勝敗だけでクリティックを更新する。

        フェーズ本体の損失には足さない。マクロや予測モデルは凍結する。
        戦術優勢クリティックを使うときは呼ばない。
        """
        if self.config.critic_batch_episodes <= 0:
            return {}
        if self.curriculum.active_subphase() == "bc":
            return {}
        episodes = self.store.sample_source(
            "rule",
            self.config.critic_batch_episodes,
            name_contains="rule-league",
        )
        episodes = [episode for episode in episodes if _rule_league_outcome(episode)]
        if not episodes:
            return {"critic_parallel_samples": 0.0}
        for episode in episodes:
            for step in episode.steps:
                events = dict(step.events or {})
                events["viewpoint"] = "tactic"
                events["train_actor"] = 0.0
                step.events = events
        apply_freeze(self.substitute, {"critic"})
        try:
            stats = update_macro_ppo(self.substitute, [step for episode in episodes for step in episode.steps], update_actor=False)
        finally:
            unfreeze_all(self.substitute)
        return {
            "critic_parallel_loss": float(stats.get("value_loss", 0.0)),
            "critic_parallel_samples": float(stats.get("samples", 0.0)),
            "critic_parallel_return": float(stats.get("mean_return", 0.0)),
        }

    def _archive_run(self, name: str) -> str:
        """この起動の重みを runs/<run_id>/ に残す。current.pt や過去の run は触らない。"""
        path = self.store.snapshot_run(
            name,
            _cpu_tree(self.substitute.state_dict()),
            getattr(self, "policy_version", "init"),
            extra={"policy_std": self._policy_std_payload()},
        )
        self._note("archived", path=path, version=getattr(self, "policy_version", "init"))
        return path

    def run(self, max_updates: int | None = None) -> None:
        limit = self.config.max_updates if max_updates is None else max_updates
        try:
            while True:
                try:
                    stats = self.train_once()
                except (MemoryError, OversizedEpisode, OSError) as exc:
                    # Bind mount / 巨大 JSON 由来。同じ step で即死ループしないようスキップして続行。
                    self._note("error_recoverable", error=f"{type(exc).__name__}: {exc}")
                    print(f"learner event=error_recoverable error={type(exc).__name__}: {exc}", flush=True)
                    time.sleep(max(self.config.sleep_s, 2.0))
                    continue
                except Exception as exc:
                    self._note("error", error=f"{type(exc).__name__}: {exc}")
                    raise
                if self.curriculum.phase == "done":
                    break
                if limit is not None and self.updates >= limit:
                    break
                if stats.get("skipped"):
                    time.sleep(self.config.sleep_s)
        finally:
            try:
                self._archive_run("final")
            except Exception as exc:
                self._note("archive_error", error=f"{type(exc).__name__}: {exc}")
