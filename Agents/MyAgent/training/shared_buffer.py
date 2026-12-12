"""ディスク上の共有リプレイ。Collector と Learner が別プロセスで読む。

- source ごとにディレクトリを分ける（rule / selfplay）
- エピソードは 1 ファイル。追加は原子的リネーム
- ルールと自己対戦は別々に、max_episodes / max_bytes を超えた古い分を捨てる
- メタに policy_version を必ず残す
- チェックポイントは current.pt を最新として上書きし、更新ごとのファイルも残す
- 学習の起動ごとに checkpoints/runs/<run_id>/ へ別保存し、過去の run は消さない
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


class OversizedEpisode(OSError):
    """バインドマウント上の巨大 JSON を読むと OOM / Docker 落ちの原因になる。"""


class SharedReplayStore:
    def __init__(
        self,
        root: str,
        max_episodes: int = 200,
        max_bytes: int = 800_000_000,
        # 1 ステップが数十 KB あるので、384 ステップでも ~25MB。読み込み自体を軽く保つ。
        max_load_bytes: int = 32_000_000,
        max_load_steps: int = 384,
        keep_versioned_checkpoints: int = 6,
    ):
        self.root = os.path.abspath(root)
        self.max_episodes = int(max_episodes)
        self.max_bytes = int(max_bytes)
        self.max_load_bytes = int(max_load_bytes)
        self.max_load_steps = int(max_load_steps)
        self.keep_versioned_checkpoints = int(keep_versioned_checkpoints)
        self.rule_dir = os.path.join(self.root, "rule")
        self.selfplay_dir = os.path.join(self.root, "selfplay")
        self.checkpoint_dir = os.path.join(self.root, "checkpoints")
        self.training_run_id = ""
        self.training_run_dir = ""
        for path in (self.rule_dir, self.selfplay_dir, self.checkpoint_dir):
            os.makedirs(path, exist_ok=True)
        # 既存バッファが上限を超えていても、起動時に一度だけ落とす。
        try:
            self._enforce_capacity()
        except OSError:
            pass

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
        stamped = []
        for path in paths:
            try:
                stamped.append((os.path.getmtime(path), path))
            except OSError:
                # 収集側が古いファイルを消した直後は、一覧に残っていてももう読めない。
                continue
        stamped.sort(key=lambda item: item[0])
        return [path for _stamp, path in stamped]

    def count(self, source: str | None = None) -> int:
        return len(self.list_paths(source))

    def load_episode(self, path: str) -> EpisodeRecord:
        size = os.path.getsize(path) if os.path.isfile(path) else 0
        if self.max_load_bytes > 0 and size > self.max_load_bytes:
            raise OversizedEpisode(f"{path} is {size} bytes (limit {self.max_load_bytes})")
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        steps = [StepRecord(**step) for step in payload.get("steps", [])]
        if self.max_load_steps > 0 and len(steps) > self.max_load_steps:
            steps = _subsample_steps(steps, self.max_load_steps)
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
        # 復元抽出は同じ軌跡を複数回返してよい。読めないファイルだけ飛ばす。
        episodes = self._load_sampled(chosen[:count], rule_paths + self_paths, count)
        return episodes

    def sample_source(
        self,
        source: str,
        count: int,
        rng=None,
        *,
        name_contains: str | None = None,
    ) -> list[EpisodeRecord]:
        """指定した source だけを読む。もう一方が空でも埋めない。"""
        import numpy as np

        rng = rng or np.random.default_rng()
        count = max(int(count), 0)
        paths = self.list_paths(source)
        if name_contains:
            paths = [path for path in paths if name_contains in os.path.basename(path)]
        if count == 0 or not paths:
            return []
        index = rng.choice(len(paths), size=min(count, len(paths)), replace=len(paths) < count)
        chosen = [paths[int(item)] for item in np.asarray(index).reshape(-1)]
        return self._load_sampled(chosen, paths, count)

    def _load_sampled(self, chosen: list[str], fallback: list[str], count: int) -> list[EpisodeRecord]:
        """選ばれた順に読む。同じパスの重複は残し、壊れたファイルは代わりを探す。"""
        episodes: list[EpisodeRecord] = []
        failed: set[str] = set()

        def load(path: str) -> EpisodeRecord | None:
            if path in failed:
                return None
            try:
                return self.load_episode(path)
            except (FileNotFoundError, json.JSONDecodeError, OversizedEpisode, OSError, MemoryError):
                failed.add(path)
                return None

        for path in chosen:
            episode = load(path)
            if episode is not None:
                episodes.append(episode)
        if len(episodes) >= count:
            return episodes[:count]
        for path in fallback:
            episode = load(path)
            if episode is None:
                continue
            episodes.append(episode)
            if len(episodes) >= count:
                break
        return episodes

    def begin_training_run(self, run_id: str | None = None) -> str:
        """この起動専用のディレクトリを作る。以前の run は残す。"""
        base = _safe_name(run_id or time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}")
        directory = os.path.join(self.checkpoint_dir, "runs", base)
        candidate = directory
        suffix = 1
        while os.path.exists(candidate):
            suffix += 1
            candidate = f"{directory}-{suffix}"
        os.makedirs(candidate)
        self.training_run_dir = candidate
        self.training_run_id = os.path.basename(candidate)
        self._append_run_index({"event": "start", "run_id": self.training_run_id, "path": candidate})
        return candidate

    def publish_checkpoint(self, state_dict: dict, policy_version: str, extra: dict | None = None) -> str:
        version = str(policy_version)
        payload = self._checkpoint_payload(state_dict, version, extra)
        path = os.path.join(self.checkpoint_dir, f"{_safe_name(version) or 'checkpoint'}.pt")
        self._save_checkpoint_file(path, payload)
        current = os.path.join(self.checkpoint_dir, "current.pt")
        version_path = os.path.join(self.checkpoint_dir, "version.txt")
        self._save_checkpoint_file(current, payload)
        with open(version_path, "w", encoding="utf-8") as handle:
            handle.write(version)
        if self.training_run_dir:
            self.snapshot_run("latest", state_dict, version, extra)
        self._prune_versioned_checkpoints(keep=path)
        return path

    def snapshot_run(self, name: str, state_dict: dict, policy_version: str, extra: dict | None = None) -> str:
        """起動ごとのディレクトリへ書く。他の run のファイルは置き換えない。"""
        if not self.training_run_dir:
            self.begin_training_run()
        safe = _safe_name(name) or "weights"
        path = os.path.join(self.training_run_dir, f"{safe}.pt")
        payload = self._checkpoint_payload(state_dict, policy_version, extra)
        payload["run_id"] = self.training_run_id
        self._save_checkpoint_file(path, payload)
        self._update_run_meta(safe, path, str(policy_version), payload["ts"])
        return path

    def _checkpoint_payload(self, state_dict: dict, policy_version: str, extra: dict | None) -> dict:
        payload = {"state_dict": state_dict, "policy_version": str(policy_version), "ts": time.time()}
        if extra:
            payload.update(extra)
        if self.training_run_id and "run_id" not in payload:
            payload["run_id"] = self.training_run_id
        return payload

    @staticmethod
    def _save_checkpoint_file(path: str, payload: dict) -> None:
        """9p / bind-mount 上の直接 torch.save が壊れることがあるので、/tmp 経由で書く。"""
        import shutil
        import tempfile

        import torch

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        last_error: Exception | None = None
        for _attempt in range(3):
            tmp_dir = tempfile.mkdtemp(prefix="myagent_ckpt_")
            tmp_path = os.path.join(tmp_dir, "checkpoint.pt")
            try:
                torch.save(payload, tmp_path)
                # 同じファイルシステムなら replace、跨ぎなら copy+replace。
                try:
                    os.replace(tmp_path, path)
                except OSError:
                    staging = path + ".tmp"
                    shutil.copy2(tmp_path, staging)
                    os.replace(staging, path)
                return
            except Exception as exc:  # noqa: BLE001 - 再試行してから上げる
                last_error = exc
                time.sleep(0.2)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        if last_error is not None:
            raise last_error

    def _update_run_meta(self, name: str, path: str, policy_version: str, ts: float) -> None:
        meta_path = os.path.join(self.training_run_dir, "meta.json")
        meta: dict = {}
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    meta = loaded
            except json.JSONDecodeError:
                meta = {}
        meta["run_id"] = self.training_run_id
        meta["updated"] = time.time()
        meta[name] = {"path": path, "policy_version": policy_version, "ts": ts}
        temp = meta_path + ".tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2)
        os.replace(temp, meta_path)

    def _append_run_index(self, row: dict) -> None:
        directory = os.path.join(self.checkpoint_dir, "runs")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "index.jsonl")
        payload = {"ts": time.time(), **row}
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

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
        """片方の収集が、もう片方のオンポリシー軌跡を消さない。"""
        for source in SOURCES:
            paths = self.list_paths(source)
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

    def _prune_versioned_checkpoints(self, keep: str | None = None) -> None:
        """更新ごとの u*.pt を溜めすぎない。current.pt と runs/ は残す。"""
        keep_n = max(int(self.keep_versioned_checkpoints), 1)
        protected = {os.path.abspath(path) for path in (keep or "",) if path}
        protected.add(os.path.abspath(os.path.join(self.checkpoint_dir, "current.pt")))
        versioned = []
        for name in os.listdir(self.checkpoint_dir):
            if not name.endswith(".pt"):
                continue
            if name == "current.pt":
                continue
            path = os.path.abspath(os.path.join(self.checkpoint_dir, name))
            if path in protected:
                continue
            try:
                versioned.append((os.path.getmtime(path), path))
            except OSError:
                continue
        versioned.sort()
        for _, path in versioned[:-keep_n]:
            self._try_remove(path)


def _subsample_steps(steps: list, limit: int) -> list:
    if limit <= 0 or len(steps) <= limit:
        return steps
    if limit == 1:
        return [steps[-1]]
    last = len(steps) - 1
    indexes = [int(round(i * last / (limit - 1))) for i in range(limit)]
    # 端を固定しつつ重複を除く
    ordered = []
    seen = set()
    for index in indexes:
        index = max(0, min(last, index))
        if index in seen:
            continue
        seen.add(index)
        ordered.append(steps[index])
    if ordered and ordered[-1] is not steps[-1]:
        ordered[-1] = steps[-1]
    return ordered


def _safe_name(text: str) -> str:
    cleaned = [ch if ch.isalnum() or ch in "-_" else "-" for ch in str(text)]
    return "".join(cleaned).strip("-")
