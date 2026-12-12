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
            self.assertEqual(store.count("rule"), 3)
            self.assertEqual(store.count("selfplay"), 2)
            self.assertEqual(store.count(), 5)
            mixed = store.sample_episodes(4, rule_fraction=0.5)
            self.assertEqual(len(mixed), 4)
            path = store.publish_checkpoint({"x": 1}, "u1")
            self.assertTrue(os.path.isfile(path))
            current, ver = store.latest_checkpoint()
            self.assertIsNotNone(current)
            self.assertEqual(ver, "u1")

    def test_rule_arrivals_do_not_delete_selfplay(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SharedReplayStore(tmp, max_episodes=2, max_bytes=10_000_000)
            for index in range(2):
                store.add_episode(EpisodeRecord(f"s{index}", "p5_macro", "u1", "selfplay", steps=[_step()]))
            for index in range(5):
                store.add_episode(EpisodeRecord(f"r{index}", "collect", "rule-teacher", "rule", steps=[_step()]))
            self.assertEqual(store.count("selfplay"), 2)
            self.assertEqual(store.count("rule"), 2)
            kept = {store.load_episode(path).episode_id for path in store.list_paths("selfplay")}
            self.assertEqual(kept, {"s0", "s1"})

    def test_listing_skips_a_file_deleted_by_the_collector(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SharedReplayStore(tmp, max_episodes=5, max_bytes=10_000_000)
            path = store.add_episode(EpisodeRecord("gone", "p4_micro", "u1", "selfplay", steps=[_step()]))
            os.remove(path)
            self.assertEqual(store.list_paths("selfplay"), [])

    def test_missing_simulator_is_logged_and_not_repeated(self):
        with tempfile.TemporaryDirectory() as tmp:
            collector = EpisodeCollector(
                CollectorConfig(store_root=tmp, mode="fight", source="selfplay", phase="p5_macro")
            )

            def missing():
                raise ModuleNotFoundError("No module named 'timeout_decorator'")

            collector._import_fight = missing
            self.assertIsNone(collector.collect_fight_once())
            self.assertIsNone(collector.collect_fight_once())
            path = os.path.join(tmp, "collector", "events.jsonl")
            with open(path, encoding="utf-8") as handle:
                lines = [line for line in handle if "simulator_unavailable" in line]
            self.assertEqual(len(lines), 1)
            self.assertIn("timeout_decorator", lines[0])

    def test_macro_start_collects_selfplay_before_curriculum_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            collector = EpisodeCollector(CollectorConfig(store_root=tmp, mode="fight", source="selfplay", phase="p5_macro"))
            self.assertTrue(collector._learned_fights_ready())
            early = EpisodeCollector(CollectorConfig(store_root=tmp, mode="fight", source="selfplay", phase="p1_micro"))
            self.assertFalse(early._learned_fights_ready())

    def test_every_matchup_includes_a_closing_doctrine(self):
        with tempfile.TemporaryDirectory() as tmp:
            collector = EpisodeCollector(CollectorConfig(store_root=tmp, mode="fight", phase="p5_macro"))
            closers = {"spread_commit", "drag_bait"}
            others = set()
            for cursor in range(48):
                roster = collector._roster_at(cursor)
                sides = {roster["red"], roster["blue"]}
                self.assertTrue(sides & closers)
                self.assertEqual(len(sides), 2)
                self.assertIn(roster["doctrine"], closers)
                others.add(roster["other"])
            self.assertGreater(len(others), 2)

    def test_each_training_run_keeps_its_own_weights(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            store = SharedReplayStore(tmp)
            store.begin_training_run("run-a")
            store.publish_checkpoint({"w": 1}, "v1")
            store.snapshot_run("final", {"w": 1}, "v1")
            store.begin_training_run("run-b")
            store.publish_checkpoint({"w": 2}, "v2")
            runs = os.path.join(tmp, "checkpoints", "runs")
            self.assertTrue(os.path.isfile(os.path.join(runs, "run-a", "latest.pt")))
            self.assertTrue(os.path.isfile(os.path.join(runs, "run-a", "final.pt")))
            self.assertTrue(os.path.isfile(os.path.join(runs, "run-b", "latest.pt")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "checkpoints", "v1.pt")))
            older = torch.load(os.path.join(runs, "run-a", "final.pt"), map_location="cpu", weights_only=False)
            newer = torch.load(os.path.join(runs, "run-b", "latest.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(older["state_dict"]["w"], 1)
            self.assertEqual(newer["state_dict"]["w"], 2)
            _current, version = store.latest_checkpoint()
            self.assertEqual(version, "v2")

    def test_rejects_empty_policy_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SharedReplayStore(tmp)
            with self.assertRaises(ValueError):
                store.add_episode(
                    EpisodeRecord("e", "collect", "", "rule", steps=[_step()])
                )


class ResumeWeightsTest(unittest.TestCase):
    def test_restart_loads_previous_weights_into_a_new_run(self):
        import torch

        from Agents.MyAgent.training.learner_worker import _cpu_tree

        with tempfile.TemporaryDirectory() as tmp:
            config = LearnerConfig(
                store_root=tmp,
                min_episodes_before_train=1,
                batch_episodes=1,
                max_updates=0,
            )
            first = LearnerWorker(config)
            param = first.substitute.parameters()[0]
            with torch.no_grad():
                param.view(-1)[0] = 42.5
            expected = float(param.detach().cpu().view(-1)[0])
            first.store.publish_checkpoint(
                _cpu_tree(first.substitute.state_dict()),
                "kept-v1",
                extra={"policy_std": first._policy_std_payload()},
            )
            first_run = first.store.training_run_dir

            second = LearnerWorker(config)
            loaded = float(second.substitute.parameters()[0].detach().cpu().view(-1)[0])
            self.assertAlmostEqual(loaded, expected, places=4)
            self.assertEqual(second.policy_version, "kept-v1")
            self.assertNotEqual(second.store.training_run_dir, first_run)
            self.assertTrue(os.path.isfile(os.path.join(first_run, "start.pt")))
            second.run(max_updates=0)
            self.assertTrue(os.path.isfile(os.path.join(second.store.training_run_dir, "final.pt")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "checkpoints", "kept-v1.pt")))
            self.assertTrue(os.path.isfile(os.path.join(first_run, "start.pt")))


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
