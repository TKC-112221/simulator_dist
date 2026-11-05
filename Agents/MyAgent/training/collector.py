"""エピソード収集ワーカー。

- offline: フレーム列からルール教師ロールアウト（テスト・ウォームアップ用）
- fight: validate と同じ Fight を軽量設定で回し、シンク経由でバッファへ書く
収集中は学習しない。チェックポイントは試合前に読み直すだけ。
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass

import torch

from Agents.MyAgent.agent import LearnedSubstitute
from Agents.MyAgent.training.bc import BehaviorCloningTrainer, collect_bc_episode_with_features
from Agents.MyAgent.training.recording import TrajectoryBuffer
from Agents.MyAgent.training.rollout import collect_micro_rl_episode
from Agents.MyAgent.training.runtime_sink import FightEpisodeSink, install_sink
from Agents.MyAgent.training.shared_buffer import SharedReplayStore


@dataclass
class CollectorConfig:
    store_root: str
    mode: str = "offline"  # offline | fight
    source: str = "rule"  # rule | selfplay
    phase: str = "collect"
    max_episodes: int = 500
    max_bytes: int = 2_000_000_000
    poll_checkpoint_s: float = 2.0
    # fight 用（validate.py 相当の既定を軽量化）
    myagent_module_path: str = "Agents/MyAgent"
    opponent_module_path: str = "Agents/BenchMark"
    myagent_id: str = "0"
    opponent_id: str = "1"
    common_dir: str = "common"
    color: str = "Red"
    time_out: float = 3.0
    youth: int = 0


class EpisodeCollector:
    def __init__(self, config: CollectorConfig):
        self.config = config
        self.store = SharedReplayStore(
            config.store_root,
            max_episodes=config.max_episodes,
            max_bytes=config.max_bytes,
        )

    def collect_offline(self, frame_episodes: list[list[dict]], count: int | None = None) -> int:
        """オフラインフレームから軌道を書く。ミクロ RL 位相では確率的ロールアウト。"""
        trainer = BehaviorCloningTrainer()
        written = 0
        episodes = frame_episodes if count is None else frame_episodes[:count]
        micro_phases = {"p1_micro", "p2_micro", "p3_micro", "p4_micro"}
        for index, frames in enumerate(episodes):
            path, version = self.store.latest_checkpoint()
            buffer = TrajectoryBuffer(keep_last=8)
            episode_id = f"offline-{int(time.time())}-{index}-{uuid.uuid4().hex[:6]}"
            phase = self.config.phase
            if phase in micro_phases and path:
                substitute = LearnedSubstitute()
                try:
                    blob = torch.load(path, map_location="cpu", weights_only=False)
                    substitute.load_state_dict(blob["state_dict"])
                except Exception:
                    substitute = trainer.substitute
                episode = collect_micro_rl_episode(
                    substitute,
                    frames,
                    buffer,
                    episode_id,
                    phase=phase,
                    policy_version=version or "learner",
                    source="selfplay",
                )
            else:
                episode = collect_bc_episode_with_features(trainer, frames, buffer, episode_id)
                episode.source = "rule"
                episode.policy_version = "rule-teacher"
            episode.phase = phase
            episode.meta.update({"collector": "offline", "checkpoint": path or ""})
            self.store.add_episode(episode)
            written += 1
        return written

    def collect_fight_once(self) -> str | None:
        """Fight を 1 試合回して共有バッファへ書く。ASRCAISim が無い環境では None。"""
        try:
            from src.fight import Fight
            from src.utils import make_match_info
            from src.validator import BaseValidator
        except Exception:
            return None

        checkpoint, version = self.store.latest_checkpoint()
        source = self.config.source
        if source == "selfplay" and not checkpoint:
            # 学習重みがまだ無いときはルール収集に落とす
            source = "rule"
            version = "rule-teacher"
            checkpoint = None

        os.environ["MYAGENT_RECORD"] = "1"
        if source == "selfplay" and checkpoint:
            os.environ["MYAGENT_CHECKPOINT"] = checkpoint
            os.environ.pop("MYAGENT_FORCE_RULE", None)
        else:
            os.environ.pop("MYAGENT_CHECKPOINT", None)
            os.environ["MYAGENT_FORCE_RULE"] = "1"

        validator = BaseValidator(
            myagent_id=self.config.myagent_id,
            myagent_module_path=self.config.myagent_module_path,
            opponent_id=self.config.opponent_id,
            opponent_module_path=self.config.opponent_module_path,
            common_dir=self.config.common_dir,
            youth=bool(self.config.youth),
        )
        if self.config.color == "Blue":
            red, blue = validator.opponent_info, validator.agent_info
        else:
            red, blue = validator.agent_info, validator.opponent_info

        match_info = make_match_info(
            red=red,
            blue=blue,
            replay=False,
            movie_dir=self.config.store_root,
            time_out=self.config.time_out,
            common_dir=self.config.common_dir,
            control_init="random",
            youth=bool(self.config.youth),
            make_log=False,
            visualize=False,
        )
        # make_match_info は replay=False だと replay キーを付けないことがある
        match_info["replay"] = False

        sink = FightEpisodeSink()
        episode_id = f"fight-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        sink.begin(
            episode_id,
            phase=self.config.phase,
            policy_version=version if source == "selfplay" else "rule-teacher",
            source=source,
            color=self.config.color,
        )
        install_sink(sink)
        path = None
        try:
            fighting = Fight(match_info)
            fighting.make_matchInfo()
            fighting.set_match()
            winner, detail = fighting.run(False)
            episode = sink.finish()
            if episode is not None and episode.steps:
                episode.meta.update(
                    {
                        "winner": winner,
                        "endReason": detail.get("endReason"),
                        "scores": detail.get("scores"),
                        "step_count": detail.get("step_count"),
                        "error": detail.get("error"),
                    }
                )
                path = self.store.add_episode(episode)
        finally:
            install_sink(None)
            os.environ.pop("MYAGENT_RECORD", None)
            os.environ.pop("MYAGENT_FORCE_RULE", None)
        return path

    def run_forever(self, idle_sleep_s: float = 1.0) -> None:
        """Collector プロセスのメインループ。"""
        while True:
            if self.config.mode == "fight":
                written = self.collect_fight_once()
                if written is None:
                    time.sleep(max(idle_sleep_s, self.config.poll_checkpoint_s))
            else:
                time.sleep(idle_sleep_s)
