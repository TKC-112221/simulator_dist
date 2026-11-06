"""ディスク上の共有リプレイ。Collector と Learner が別プロセスで読む。

- source ごとにディレクトリを分ける（rule / selfplay）
- エピソードは 1 ファイル。追加は原子的リネーム
- FIFO で max_episodes / max_bytes を超えた分を捨てる
- メタに policy_version を必ず残す
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict
from typing import Iterable

from Agents.MyAgent.training.recording import EpisodeRecord, StepRecord, _to_jsonable


SOURCES = ("rule", "selfplay")


class SharedReplayStore:
    def __init__(
        self,
        root: str,
        max_episodes: int = 500,
        max_bytes: int = 2_000_000_000,
    ):
        self.root = os.path.abspath(root)
        self.max_episodes = int(max_episodes)
        self.max_bytes = int(max_bytes)
        self.rule_dir = os.path.join(self.root, "rule")
        self.selfplay_dir = os.path.join(self.root, "selfplay")
        self.checkpoint_dir = os.path.join(self.root, "checkpoints")
        for path in (self.rule_dir, self.selfplay_dir, self.checkpoint_dir):
            os.makedirs(path, exist_ok=True)

    def add_episode(self, episode: EpisodeRecord) -> str:
        if episode.source not in SOURCES:
            raise ValueError(f"source は {SOURCES} のいずれかです: {episode.source}")
        if not episode.policy_version:
            raise ValueError("policy_version が空です")
        directory = self.rule_dir if episode.source == "rule" else self.selfplay_dir
        name = f"{int(time.time() * 1000)}_{episode.policy_version}_{uuid.uuid4().hex[:8]}.json"
        final_path = os.path.join(directory, name)
        temp_path = final_path + ".tmp"
        payload = _to_jsonable(asdict(episode))
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
        os.replace(temp_path, final_path)
        self._enforce_capacity()
        return final_path

    def list_paths(self, source: str | None = None) -> list[str]:
        if source is None:
            paths = self._list_dir(self.rule_dir) + self._list_dir(self.selfplay_dir)
        elif source == "rule":
            paths = self._list_dir(self.rule_dir)
        elif source == "selfplay":
            paths = self._list_dir(self.selfplay_dir)
        else:
            raise ValueError(source)
        return sorted(paths, key=lambda path: os.path.getmtime(path))

    def count(self, source: str | None = None) -> int:
        return len(self.list_paths(source))

    def load_episode(self, path: str) -> EpisodeRecord:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        steps = [StepRecord(**step) for step in payload.get("steps", [])]
        return EpisodeRecord(
            episode_id=payload["episode_id"],
            phase=payload.get("phase", ""),
            policy_version=payload.get("policy_version", ""),
            source=payload.get("source", ""),
            steps=steps,
            meta=payload.get("meta", {}),
        )

    def sample_episodes(
        self,
        count: int,
        *,
        rule_fraction: float = 0.2,
        rng=None,
    ) -> list[EpisodeRecord]:
        """プランどおり rule 側の比率を概ね固定してサンプリングする。"""
        import numpy as np

        rng = rng or np.random.default_rng()
        count = max(int(count), 0)
        if count == 0:
            return []
        rule_n = int(round(count * float(rule_fraction)))
        self_n = count - rule_n
        rule_paths = self.list_paths("rule")
        self_paths = self.list_paths("selfplay")
        chosen = []
        if rule_paths and rule_n:
            index = rng.choice(len(rule_paths), size=min(rule_n, len(rule_paths)), replace=len(rule_paths) < rule_n)
            chosen.extend(rule_paths[int(i)] for i in np.asarray(index).reshape(-1))
        if self_paths and self_n:
            index = rng.choice(len(self_paths), size=min(self_n, len(self_paths)), replace=len(self_paths) < self_n)
            chosen.extend(self_paths[int(i)] for i in np.asarray(index).reshape(-1))
        # 片側が空なら残った側で埋める
        while len(chosen) < count and (rule_paths or self_paths):
            pool = self_paths or rule_paths
            chosen.append(pool[int(rng.integers(0, len(pool)))])
        # 収集側が容量超過でファイルを消すと、一覧の直後に開くと消えている。
        episodes = []
        seen = set()
        for path in list(chosen[:count]) + rule_paths + self_paths:
            if path in seen:
                continue
            seen.add(path)
            try:
                episodes.append(self.load_episode(path))
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            if len(episodes) >= count:
                break
        return episodes

    def publish_checkpoint(self, state_dict: dict, policy_version: str, extra: dict | None = None) -> str:
        import torch

        version = str(policy_version)
        payload = {"state_dict": state_dict, "policy_version": version, "ts": time.time()}
        if extra:
            payload.update(extra)
        path = os.path.join(self.checkpoint_dir, f"{version}.pt")
        torch.save(payload, path)
        current = os.path.join(self.checkpoint_dir, "current.pt")
        version_path = os.path.join(self.checkpoint_dir, "version.txt")
        temp = current + ".tmp"
        torch.save(payload, temp)
        os.replace(temp, current)
        with open(version_path, "w", encoding="utf-8") as handle:
            handle.write(version)
        return path

    def latest_checkpoint(self) -> tuple[str | None, str]:
        current = os.path.join(self.checkpoint_dir, "current.pt")
        version_path = os.path.join(self.checkpoint_dir, "version.txt")
        version = "untrained"
        if os.path.isfile(version_path):
            with open(version_path, encoding="utf-8") as handle:
                version = handle.read().strip() or version
        if os.path.isfile(current):
            return current, version
        return None, version

    def _list_dir(self, directory: str) -> list[str]:
        if not os.path.isdir(directory):
            return []
        return [
            os.path.join(directory, name)
            for name in os.listdir(directory)
            if name.endswith(".json") and not name.endswith(".tmp")
        ]

    def _enforce_capacity(self) -> None:
        paths = self.list_paths()
        while len(paths) > self.max_episodes:
            oldest = paths.pop(0)
            self._try_remove(oldest)
        total = sum(os.path.getsize(path) for path in paths if os.path.isfile(path))
        while paths and total > self.max_bytes:
            oldest = paths.pop(0)
            size = os.path.getsize(oldest) if os.path.isfile(oldest) else 0
            self._try_remove(oldest)
            total -= size

    @staticmethod
    def _try_remove(path: str) -> None:
        try:
            os.remove(path)
        except OSError:
            pass
