"""共有バッファと offline 並列収集・学習の単体テスト。"""

from __future__ import annotations

import os
import tempfile
import unittest

from Agents.MyAgent.architecture.test_dataflow import calm_frame, inbound_missile_frame
from Agents.MyAgent.training.collector import CollectorConfig, EpisodeCollector
from Agents.MyAgent.training.learner_worker import LearnerConfig, LearnerWorker
from Agents.MyAgent.training.recording import EpisodeRecord, StepRecord
from Agents.MyAgent.training.shared_buffer import SharedReplayStore


def _step(**overrides):
    payload = dict(
        time=0.0,
        dt=1.0,
        own_id="own",
        team="Red",
        history_len=1,
        weapon_team_remaining=8,
        weapon_ratio=[1.0],
        threat_index=0.0,
        danger_index=0.0,
        danger_batch=[0.0],
        aggressiveness=0.0,
        command_pose=[0.0] * 6,
        command_enemy=[0.0] * 8,
        weapon_permit=[0.0],
        communication=[0.0] * 8,
        action_attitude=[0.0] * 4,
        action_direction=[0.0, 1.0, 0.0],
        action_speed=300.0,
        launch=False,
        feedback_danger=0.0,
        feedback_weapon=[0.0] * 4,
        feedback_energy=0.5,
        prediction_mean_confidence=0.5,
        prediction_enemy_energy=0.0,
        prediction_missile_energy=0.0,
        teacher={"danger": [0.0], "macro": [0.0] * 24, "micro": [0.0] * 9, "prediction": [0.0] * 7},
        features={"danger": [0.0] * 8, "macro": [0.0] * 8, "micro": [0.0] * 8, "history": [0.0] * 8, "local": [0.0] * 16},
    )
    payload.update(overrides)
    return StepRecord(**payload)


class SharedBufferTest(unittest.TestCase):
    def test_fifo_and_source_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SharedReplayStore(tmp, max_episodes=3, max_bytes=10_000_000)
            for index in range(5):
                episode = EpisodeRecord(
                    episode_id=f"e{index}",
                    phase="collect",
                    policy_version="v1",
                    source="rule" if index % 2 == 0 else "selfplay",
                    steps=[_step()],
                )
                store.add_episode(episode)
            self.assertEqual(store.count(), 3)
            mixed = store.sample_episodes(4, rule_fraction=0.5)
            self.assertEqual(len(mixed), 4)
            path = store.publish_checkpoint({"x": 1}, "u1")
            self.assertTrue(os.path.isfile(path))
            current, ver = store.latest_checkpoint()
            self.assertIsNotNone(current)
            self.assertEqual(ver, "u1")

    def test_rejects_empty_policy_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SharedReplayStore(tmp)
            with self.assertRaises(ValueError):
                store.add_episode(
                    EpisodeRecord("e", "collect", "", "rule", steps=[_step()])
                )


class ParallelOfflineTest(unittest.TestCase):
    def test_collector_then_learner(self):
        with tempfile.TemporaryDirectory() as tmp:
            collector = EpisodeCollector(
                CollectorConfig(store_root=tmp, mode="offline", max_episodes=32)
            )
            frames = [
                [calm_frame(time=0.0), calm_frame(time=1.0)],
                [inbound_missile_frame(time=0.0), inbound_missile_frame(time=1.0)],
            ]
            written = collector.collect_offline(frames)
            self.assertEqual(written, 2)
            self.assertGreaterEqual(collector.store.count("rule"), 2)

            learner = LearnerWorker(
                LearnerConfig(
                    store_root=tmp,
                    min_episodes_before_train=1,
                    batch_episodes=2,
                    bc_epochs=1,
                    rule_fraction=1.0,
                )
            )
            stats = learner.train_once()
            self.assertNotIn("skipped", stats)
            self.assertGreaterEqual(stats["samples"], 1.0)
            current, version = collector.store.latest_checkpoint()
            self.assertIsNotNone(current)
            self.assertTrue(version.startswith("u"))
