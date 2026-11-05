"""戦闘中のエージェントから軌跡を集めるプロセス内シンク。

Collector が Fight の前後で begin/end する。agent.deploy は try_record_step を呼ぶだけ。
"""

from __future__ import annotations

import threading
from typing import Any

from Agents.MyAgent.training.recording import EpisodeRecord, serialize_pipeline_step

_LOCK = threading.Lock()
_SINK: "FightEpisodeSink | None" = None


class FightEpisodeSink:
    def __init__(self):
        self.episode: EpisodeRecord | None = None

    def begin(
        self,
        episode_id: str,
        *,
        phase: str,
        policy_version: str,
        source: str,
        **meta: Any,
    ) -> None:
        self.episode = EpisodeRecord(
            episode_id=str(episode_id),
            phase=str(phase),
            policy_version=str(policy_version),
            source=str(source),
            meta=dict(meta),
        )

    def record(self, pipeline_step, *, teacher=None, features=None, events=None) -> None:
        if self.episode is None:
            return
        # source=rule のときは教師を自分自身にして BC 可能にする
        if teacher is None and self.episode.source == "rule":
            teacher = pipeline_step
        record = serialize_pipeline_step(
            pipeline_step,
            teacher=teacher,
            features=features,
            events=events,
        )
        self.episode.append(record)

    def finish(self) -> EpisodeRecord | None:
        episode = self.episode
        self.episode = None
        return episode


def install_sink(sink: FightEpisodeSink | None) -> None:
    global _SINK
    with _LOCK:
        _SINK = sink


def try_record_step(pipeline_step, *, teacher=None, features=None, events=None) -> None:
    with _LOCK:
        sink = _SINK
    if sink is None:
        return
    try:
        sink.record(pipeline_step, teacher=teacher, features=features, events=events)
    except Exception:
        return
