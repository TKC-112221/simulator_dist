"""全判断の学習クラスと、記録・BC・学習ループの骨格を確認する。"""

from __future__ import annotations

import math
import os
import tempfile
import unittest

import numpy as np
import torch

from Agents.MyAgent.agent import (
    CentralizedCritic,
    CommandVector,
    CommunicationVector,
    DangerIndexModel,
    MacroAgent,
    MicroAction,
    MicroAgent,
    StatePredictor,
    decode_macro,
    decode_micro,
    encode_macro_target,
    encode_micro_target,
)
from Agents.MyAgent.agent import (
    LearnedCentralizedCritic,
    LearnedDangerIndexModel,
    LearnedMacroAgent,
    LearnedMicroAgent,
    LearnedStatePredictor,
    LearnedSubstitute,
    build_learned_pipeline,
    build_rule_based_pipeline,
)
from Agents.MyAgent.agent import OWN_DIM, TRACK_DIM, encode_history, encode_step, history_dim
from Agents.MyAgent.architecture.test_dataflow import calm_frame, history_from, inbound_missile_frame
from Agents.MyAgent.training import (
    BehaviorCloningTrainer,
    MetricsLogger,
    MicroRewardInputs,
    MicroRewardWeights,
    TrainConfig,
    TrainingLoop,
    TrajectoryBuffer,
    collect_bc_episode_with_features,
    micro_reward,
)
from Agents.MyAgent.training.rewards import (
    MissileDefeatInput,
    death_penalty,
    missile_defeat_flags,
    missile_neutralized,
    on_target_obedience,
    scheduled_sharpness,
)


class ArchitectureUpgradeTest(unittest.TestCase):
    def test_nets_are_upgraded_types(self):
        from Agents.MyAgent.agent import (
            CriticNet,
            DangerNet,
            EntityResidualNet,
            MacroNet,
            MicroNet,
        )

        sub = LearnedSubstitute()
        self.assertIsInstance(sub.predictor.net, EntityResidualNet)
        self.assertIsInstance(sub.danger_model.net, DangerNet)
        self.assertIsInstance(sub.macro.net, MacroNet)
        self.assertIsInstance(sub.micro.net, MicroNet)
        self.assertIsInstance(sub.critic.net, CriticNet)

    def test_entity_tokens_and_temporal_micro(self):
        from Agents.MyAgent.agent import build_entity_tokens, encode_history_sequence

        history = history_from([calm_frame(), calm_frame(time=1.0), inbound_missile_frame(time=2.0)])
        tokens, mask = build_entity_tokens(history.latest)
        self.assertGreaterEqual(tokens.shape[0], 1)
        self.assertEqual(tokens.shape[1], 16)
        self.assertEqual(mask.shape[0], tokens.shape[0])
        seq = encode_history_sequence(history)
        self.assertEqual(seq.shape[0], 3)
        pipe = build_learned_pipeline()
        step = pipe.step(history)
        self.assertTrue(np.isfinite(step.danger.danger_index))

    def test_macro_net_accepts_empty_comms_and_entities(self):
        """attention query は features+pooled。結合漏れだと 1452x1516 matmul になる。"""
        import torch
        from Agents.MyAgent.agent import COMM_DIM, MACRO_OUTPUT_DIM, LearnedMacroAgent

        agent = LearnedMacroAgent()
        feat = torch.zeros(agent.net.feature_dim)
        comms = torch.zeros(0, COMM_DIM)
        out = agent.net(feat, comms, entities=None, entity_mask=None)
        self.assertEqual(out.numel(), MACRO_OUTPUT_DIM)
        history = history_from([calm_frame()])
        step = build_learned_pipeline().step(history)
        self.assertEqual(step.macro.command.target_pose.shape, (6,))


class LearnedSubstituteTest(unittest.TestCase):
    def test_learned_classes_inherit_the_same_parents(self):
        pairs = (
            (LearnedStatePredictor, StatePredictor),
            (LearnedDangerIndexModel, DangerIndexModel),
            (LearnedMacroAgent, MacroAgent),
            (LearnedMicroAgent, MicroAgent),
            (LearnedCentralizedCritic, CentralizedCritic),
        )
        for implementation, parent in pairs:
            self.assertTrue(issubclass(implementation, parent))

    def test_learned_pipeline_respects_contracts(self):
        for frame in (calm_frame(), inbound_missile_frame()):
            with self.subTest(frame=frame.get("enemy_missiles", "calm")):
                step = build_learned_pipeline().step(history_from([frame]))
                self.assertEqual(step.action.desired_direction.shape, (3,))
                self.assertAlmostEqual(float(np.linalg.norm(step.action.desired_direction)), 1.0, places=4)
                self.assertGreater(step.action.desired_speed, 0.0)
                self.assertGreaterEqual(step.danger.danger_index, 0.0)
                self.assertLessEqual(step.danger.danger_index, 1.0)
                self.assertLessEqual(float(np.sum(step.macro.command.weapon_permit)), 1.0 + 1e-6)

    def test_decode_blocks_launch_without_permit(self):
        raw = np.zeros(9)
        raw[-1] = 1.0
        blocked = decode_micro(raw, np.array([0.0]))
        self.assertFalse(blocked.launch)
        allowed = decode_micro(raw, np.array([1.0]))
        self.assertTrue(allowed.launch)

    def test_stage1_snaps_cover(self):
        raw = np.zeros(24)
        raw[16] = 0.6  # tanh 空間。(0.6 + 1) / 2 = 0.8
        stage1 = decode_macro(raw, "own", np.zeros(3), stage=1)
        stage2 = decode_macro(raw, "own", np.zeros(3), stage=2)
        self.assertEqual(float(stage1.communication.values[0]), 1.0)
        self.assertAlmostEqual(float(stage2.communication.values[0]), 0.8)

    def test_permit_logit_is_not_clipped_away(self):
        raw = np.zeros(24)
        raw[15] = -2.0
        blocked = decode_macro(raw, "own", np.zeros(3), stage=2)
        self.assertEqual(float(blocked.command.weapon_permit[0]), 0.0)
        raw[15] = 2.0
        allowed = decode_macro(raw, "own", np.zeros(3), stage=2)
        self.assertEqual(float(allowed.command.weapon_permit[0]), 1.0)

    def test_micro_sees_relative_pose_and_fence_margin(self):
        from Agents.MyAgent.agent import (
            DangerOutput,
            StatePrediction,
            micro_feature_dim,
            micro_features,
            parse_step,
        )
        from Agents.MyAgent.architecture.test_dataflow import ownship

        frame = calm_frame()
        frame["d_line"] = 100000.0
        frame["d_out"] = 120000.0
        frame["ownship"] = ownship(position=[0.0, 90000.0, -10000.0])
        observation = parse_step(frame)
        far_frame = calm_frame()
        far_frame["d_line"] = 100000.0
        far_frame["d_out"] = 120000.0
        near = encode_step(observation)
        wide = encode_step(parse_step(far_frame))
        self.assertLess(near[-4], wide[-4])
        command = CommandVector(
            np.array([1000.0, 90000.0, -10000.0, 0.0, 300.0, 0.0]),
            np.array([0.0, 1.0, 0.0, 0.2, 0.0, 1.0, 1.0, 0.0]),
            0.5,
            np.array([1.0]),
        )
        empty = StatePrediction(1.0, (), 0.0, 0.0, 0.0)
        features = micro_features(observation, empty, DangerOutput(0.0, 0.5), command)
        self.assertEqual(features.shape, (micro_feature_dim(),))
        self.assertLess(micro_feature_dim(), 64)
        pose_x = OWN_DIM + 4 + 1
        # team_forward は東。北への 1000m は、前進軸では 0、右（南が正）では負。
        self.assertAlmostEqual(float(features[pose_x]), 0.0, places=5)
        self.assertAlmostEqual(float(features[pose_x + 1]), -1000.0 / 20000.0, places=5)
        self.assertAlmostEqual(float(features[-1]), 1.0, places=5)
        absent = CommandVector(
            np.array([1000.0, 90000.0, -10000.0, 0.0, 300.0, 0.0]),
            np.array([0.0, 1.0, 0.0, 0.2, 0.0, 1.0, 1.0, 0.0]),
            0.5,
            np.array([1.0]),
            has_target_pose=False,
        )
        masked = micro_features(observation, empty, DangerOutput(0.0, 0.5), absent)
        self.assertAlmostEqual(float(masked[-1]), 0.0, places=5)
        self.assertTrue(np.allclose(masked[pose_x:pose_x + 6], 0.0))

    def test_checkpoint_roundtrip(self):
        made = LearnedSubstitute()
        with torch.no_grad():
            for param in made.macro.parameters():
                param.add_(0.1)
                break
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as handle:
            path = handle.name
        made.save(path)
        restored = LearnedSubstitute()
        restored.load(path)
        for left, right in zip(made.macro.parameters(), restored.macro.parameters()):
            self.assertTrue(torch.allclose(left, right))
            break

    def test_feature_vector_matches_its_declared_length(self):
        encoded = encode_history(history_from([calm_frame(), calm_frame(time=1.0)]))
        self.assertEqual(encoded.shape, (history_dim(),))
        self.assertTrue(np.all(np.isfinite(encoded)))

    def test_tracks_use_altitude_direction_and_elevation(self):
        frame = calm_frame()
        frame["enemy_escorts"] = [{
            "id": "escort",
            "position": [0.0, 40000.0, -15000.0],
            "velocity": [0.0, -200.0, 0.0],
            "alive": True,
        }]
        encoded = encode_step(history_from([frame]).latest)
        enemy = encoded[OWN_DIM + TRACK_DIM * 8:OWN_DIM + TRACK_DIM * 9]
        self.assertAlmostEqual(enemy[0], 0.5)
        escort = encoded[OWN_DIM + TRACK_DIM * 16:OWN_DIM + TRACK_DIM * 17]
        self.assertAlmostEqual(escort[0], 0.75)
        self.assertAlmostEqual(escort[12], 1.0)


class RecordingAndLoopTest(unittest.TestCase):
    def test_trajectory_buffer_roundtrip(self):
        buffer = TrajectoryBuffer(keep_last=8)
        trainer = BehaviorCloningTrainer()
        collect_bc_episode_with_features(trainer, [calm_frame(), calm_frame(time=1.0)], buffer, "ep0")
        self.assertEqual(len(buffer.episodes), 1)
        self.assertEqual(len(buffer.episodes[0].steps), 2)
        self.assertIsNotNone(buffer.episodes[0].steps[0].teacher)
        self.assertIsNotNone(buffer.episodes[0].steps[0].features)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "traj.jsonl")
            buffer.save_jsonl(path)
            loaded = TrajectoryBuffer.load_jsonl(path)
        self.assertEqual(len(loaded.episodes[0].steps), 2)

    def test_metrics_logger_appends(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "metrics.jsonl")
            logger = MetricsLogger(path)
            logger.log("bc", 1, bc_loss=0.5)
            logger.log("p0_predictor", 2, pred_loss=0.1)
            with open(path, encoding="utf-8") as handle:
                lines = handle.read().strip().splitlines()
        self.assertEqual(len(lines), 2)

    def test_bc_warmup_reduces_loss(self):
        frames = [
            [calm_frame(time=0.0), calm_frame(time=1.0), calm_frame(time=2.0)],
            [inbound_missile_frame(time=0.0), inbound_missile_frame(time=1.0)],
        ]
        trainer = BehaviorCloningTrainer(lr=1e-2)
        buffer = TrajectoryBuffer()
        for index, episode in enumerate(frames):
            collect_bc_episode_with_features(trainer, episode, buffer, f"e{index}")
        before = trainer.fit_steps(buffer.all_steps(), epochs=1, batch_size=4)["bc_loss"]
        after = trainer.fit_steps(buffer.all_steps(), epochs=8, batch_size=4)["bc_loss"]
        self.assertLess(after, before + 1e-6)

    def test_training_loop_bc_to_p1(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = TrainConfig(
                run_dir=tmp,
                bc_epochs=2,
                p0_epochs=1,
                p1_epochs=1,
                keep_episodes=16,
            )
            loop = TrainingLoop(config)
            state = loop.run(
                [
                    [calm_frame(time=0.0), calm_frame(time=1.0), calm_frame(time=2.0)],
                    [inbound_missile_frame(time=0.0), inbound_missile_frame(time=1.0)],
                ],
                stop_after="p1_micro",
            )
            self.assertTrue(os.path.exists(os.path.join(tmp, "metrics.jsonl")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "trajectories.jsonl")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "checkpoint.pt")))
            self.assertEqual(state.phase, "p1_micro")


class PlanFormulaTest(unittest.TestCase):
    def test_death_penalty_is_sharpest_when_defensive(self):
        heavy = death_penalty(-1.0, n_t=1.0, scale=1.0)
        light = death_penalty(1.0, n_t=1.0, scale=1.0)
        self.assertAlmostEqual(heavy, -1.0)
        self.assertAlmostEqual(light, -math.exp(-2.0))

    def test_hit_rate_schedules_the_penalty_sharpness(self):
        self.assertAlmostEqual(scheduled_sharpness(0.2, 0.5, 0.5, 2.0), 0.5)
        self.assertAlmostEqual(scheduled_sharpness(1.0, 0.5, 0.5, 2.0), 2.0)

    def test_pose_reward_on_target_exceeds_the_kill_bonus(self):
        weights = MicroRewardWeights()
        self.assertGreater(on_target_obedience(), weights.kill + weights.designated)

    def test_phase_rewards_follow_the_milestones(self):
        on_target = MicroRewardInputs(0.0, 0.0, 0.0, 15000.0, 1.0, killed=True, designated_hit=True, died=True)
        defensive = MicroRewardInputs(
            1000.0, 0.2, 10.0, 15000.0, -1.0, died=True, neutralized=2, elapsed_steps=4
        )
        self.assertEqual(micro_reward(1, on_target)["kill"], 0.0)
        self.assertGreater(micro_reward(2, on_target)["designated"], 0.0)
        self.assertAlmostEqual(micro_reward(3, defensive)["death"], -1.0)
        self.assertAlmostEqual(micro_reward(4, on_target)["kill"], 0.2)

    def test_missile_defeat_flags(self):
        speed = missile_defeat_flags(MissileDefeatInput(
            missile_position=np.array([40.0, 0.0, -10000.0]),
            missile_velocity=np.array([100.0, 0.0, 0.0]),
            own_position=np.array([0.0, 0.0, -10000.0]),
            own_velocity=np.array([300.0, 0.0, 0.0]),
            own_altitude=10000.0,
            missile_altitude=10000.0,
        ))
        self.assertTrue(speed["kinematic_speed"])
        ground = missile_defeat_flags(MissileDefeatInput(
            missile_position=np.array([0.0, 0.0, 20.0]),
            missile_velocity=np.array([800.0, 0.0, 0.0]),
            own_position=np.array([5000.0, 0.0, -1000.0]),
            own_velocity=np.array([300.0, 0.0, 0.0]),
            own_altitude=1000.0,
            missile_altitude=-5.0,
        ))
        self.assertTrue(missile_neutralized(ground))


class EncodeDecodeTest(unittest.TestCase):
    def test_macro_encode_decode_roundtrip_roughly(self):
        command = CommandVector(
            np.array([1000.0, 2000.0, -10000.0, 0.0, 300.0, 0.0]),
            np.array([0.0, 1.0, 0.0, 0.3, 0.0, 1.0, 1.0, 0.0]),
            0.5,
            np.array([1.0]),
        )
        comm = CommunicationVector("own", np.array([1.0, 0.0, 0.2, 0.5, 0.0, 1.0, 0.0, 0.8]))
        from Agents.MyAgent.agent import MacroOutput

        original = MacroOutput(comm, command)
        raw = encode_macro_target(original, np.array([0.0, 0.0, -10000.0]))
        decoded = decode_macro(raw, "own", np.array([0.0, 0.0, -10000.0]), stage=2)
        self.assertTrue(np.allclose(decoded.command.target_pose, original.command.target_pose, atol=1e-5))
        self.assertAlmostEqual(decoded.command.aggressiveness_scalar, 0.5)

    def test_micro_encode_decode_roundtrip(self):
        action = MicroAction(0.1, -0.2, 0.3, 0.4, True, "bandit", np.array([0.0, 1.0, 0.0]), 300.0)
        raw = encode_micro_target(action)
        decoded = decode_micro(raw, np.array([1.0]), "bandit")
        self.assertAlmostEqual(decoded.pitch, 0.1, places=5)
        self.assertTrue(decoded.launch)
        self.assertAlmostEqual(decoded.desired_speed, 300.0, places=4)
