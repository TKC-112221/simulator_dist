"""BC→RL curriculum・PPO・freeze・P7 周回の単体テスト。"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import torch

from Agents.MyAgent.agent import LearnedSubstitute, MICRO_OUTPUT_DIM
from Agents.MyAgent.architecture.test_dataflow import calm_frame
from Agents.MyAgent.training.bc import BehaviorCloningTrainer, collect_bc_episode_with_features
from Agents.MyAgent.training.curriculum import (
    DEFAULT_UPDATES,
    FREEZE_MAP,
    CurriculumState,
    advance,
    apply_freeze,
    load_curriculum,
    publish_curriculum,
    resolve_finetune_cycles,
)
from Agents.MyAgent.training.envs.missile_evasion import build_evasion_frames
from Agents.MyAgent.training.envs.scripted_micro import build_scripted_command, mutate_frames_for_phase
from Agents.MyAgent.training.finetune import configure_finetune
from Agents.MyAgent.training.hindsight import expand_with_hindsight
from Agents.MyAgent.training.learner_worker import LearnerConfig, LearnerWorker
from Agents.MyAgent.training.phase_updates import update_predictor
from Agents.MyAgent.training.ppo import compute_gae, ppo_policy_loss
from Agents.MyAgent.training.recording import EpisodeRecord, StepRecord, TrajectoryBuffer
from Agents.MyAgent.training.rl_policy import StochasticMicroPolicy, as_tensor
from Agents.MyAgent.training.shared_buffer import SharedReplayStore
from Agents.MyAgent.training.vge import select_vge_action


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
        events={},
        teacher={"danger": [0.0], "macro": [0.0] * 24, "micro": [0.0] * 9, "prediction": [0.0] * 7},
        features={
            "danger": [0.0] * 8,
            "macro": [0.0] * 8,
            "macro_comms": [],
            "micro": [0.0] * 8,
            "history": [0.0] * 8,
            "local": [0.0] * 16,
        },
    )
    payload.update(overrides)
    return StepRecord(**payload)


class CurriculumTest(unittest.TestCase):
    def test_freeze_map_micro_excludes_macro(self):
        self.assertIn("micro", FREEZE_MAP["p1_micro"])
        self.assertNotIn("macro", FREEZE_MAP["p1_micro"])
        self.assertIn("macro", FREEZE_MAP["p5_macro"])
        self.assertNotIn("micro", FREEZE_MAP["p5_macro"])

    def test_apply_freeze(self):
        sub = LearnedSubstitute()
        apply_freeze(sub, FREEZE_MAP["p1_micro"])
        self.assertTrue(any(p.requires_grad for p in sub.micro.parameters()))
        self.assertFalse(any(p.requires_grad for p in sub.macro.parameters()))

    def test_advance_into_finetune(self):
        state = CurriculumState(phase="p6_hindsight", phase_updates=DEFAULT_UPDATES["p6_hindsight"] - 1)
        configure_finetune(state, finetune_cycles=2, finetune_steps_per_phase=1)
        # 予算を使い切る
        state = advance(state)
        self.assertEqual(state.phase, "p7")
        self.assertEqual(state.active_subphase(), "p0_predictor")

    def test_finetune_cycles_zero_skips(self):
        state = CurriculumState(phase="p6_hindsight", phase_updates=DEFAULT_UPDATES["p6_hindsight"] - 1)
        configure_finetune(state, finetune_cycles=0)
        state = advance(state)
        self.assertEqual(state.phase, "done")

    def test_resolve_env(self):
        os.environ["MYAGENT_FINETUNE_CYCLES"] = "4"
        try:
            self.assertEqual(resolve_finetune_cycles(None), 4)
            self.assertEqual(resolve_finetune_cycles(2), 2)
        finally:
            os.environ.pop("MYAGENT_FINETUNE_CYCLES", None)

    def test_publish_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = CurriculumState(phase="p2_micro", finetune_cycles_total=3)
            publish_curriculum(tmp, state)
            loaded = load_curriculum(tmp)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.phase, "p2_micro")
            self.assertEqual(loaded.finetune_cycles_total, 3)


class PPOTest(unittest.TestCase):
    def test_gae_shape(self):
        rewards = np.array([1.0, 0.0, 1.0])
        values = np.array([0.5, 0.5, 0.5])
        dones = np.array([0.0, 0.0, 1.0])
        adv, ret = compute_gae(rewards, values, dones)
        self.assertEqual(adv.shape, (3,))
        self.assertEqual(ret.shape, (3,))

    def test_policy_loss_runs(self):
        log_prob = torch.zeros(4)
        old = torch.zeros(4)
        adv = torch.ones(4)
        loss = ppo_policy_loss(log_prob, old, adv, 0.2)
        self.assertTrue(torch.isfinite(loss))

    def test_stochastic_micro_sample(self):
        sub = LearnedSubstitute()
        policy = StochasticMicroPolicy(sub.micro.net, MICRO_OUTPUT_DIM)
        feat = as_tensor(np.zeros(sub.micro.net.in_dim if hasattr(sub.micro.net, "in_dim") else 730))
        # DeltaNet は in_dim を持つ
        feat = as_tensor(np.zeros(sub.micro.net.in_dim))
        sample = policy.act(feat)
        self.assertEqual(sample.action.numel(), MICRO_OUTPUT_DIM)

    def test_stochastic_micro_batch_evaluate(self):
        """PPO minibatch で DeltaNet が [B, out] を保ち、log_std と整合すること。"""
        sub = LearnedSubstitute()
        policy = StochasticMicroPolicy(sub.micro.net, MICRO_OUTPUT_DIM)
        batch = 9
        feat = as_tensor(np.zeros((batch, sub.micro.net.in_dim)))
        mean = policy.mean(feat)
        self.assertEqual(tuple(mean.shape), (batch, MICRO_OUTPUT_DIM))
        action = mean.detach()
        log_prob, entropy = policy.evaluate(feat, action)
        self.assertEqual(tuple(log_prob.shape), (batch,))
        self.assertEqual(tuple(entropy.shape), (batch,))


class EnvTest(unittest.TestCase):
    def test_scripted_command(self):
        from Agents.MyAgent.agent import parse_step

        obs = parse_step(calm_frame())
        cmd = build_scripted_command(obs, phase="p1_micro")
        self.assertEqual(cmd.aggressiveness_scalar, 1.0)
        cmd3 = build_scripted_command(obs, phase="p3_micro", step=0, rng=np.random.default_rng(0))
        self.assertIn(cmd3.aggressiveness_scalar, (-1.0, 1.0))

    def test_evasion_frames(self):
        frames = build_evasion_frames(4, seed=1)
        self.assertEqual(len(frames), 4)
        self.assertIn("enemy_missiles", frames[0])

    def test_mutate_p2(self):
        frames = mutate_frames_for_phase([calm_frame()], "p2_micro", rng=np.random.default_rng(0))
        self.assertEqual(len(frames), 1)


class HindsightVgeTest(unittest.TestCase):
    def test_augment(self):
        ep = EpisodeRecord("e", "p6", "v", "selfplay", steps=[_step(command_pose=[1, 0, 0, 0, 1, 0])])
        out = expand_with_hindsight([ep])
        self.assertGreater(len(out), 1)

    def test_vge_select(self):
        sub = LearnedSubstitute()
        mean = np.zeros(24)
        feat = np.zeros(sub.critic.net.in_dim)
        chosen = select_vge_action(mean, sub.critic.net, feat, use_vge_prob=1.0, n=4, rng=np.random.default_rng(0))
        self.assertEqual(chosen.shape, (24,))


class LearnerPhaseTest(unittest.TestCase):
    def test_bc_gate_blocks_rl_without_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = LearnerWorker(
                LearnerConfig(
                    store_root=tmp,
                    start_phase="p1_micro",
                    require_bc_checkpoint=True,
                    min_episodes_before_train=1,
                    max_updates=1,
                )
            )
            stats = worker.train_once()
            self.assertEqual(stats.get("bc_gate"), 1.0)

    def test_learner_advances_phases_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SharedReplayStore(tmp)
            trainer = BehaviorCloningTrainer()
            buffer = TrajectoryBuffer(8)
            frames = [calm_frame(time=float(t)) for t in range(3)]
            for index in range(3):
                ep = collect_bc_episode_with_features(trainer, frames, buffer, f"e{index}")
                ep.source = "rule"
                ep.policy_version = "rule-teacher"
                store.add_episode(ep)
            store.publish_checkpoint(trainer.substitute.state_dict(), "bc0")

            worker = LearnerWorker(
                LearnerConfig(
                    store_root=tmp,
                    start_phase="bc",
                    require_bc_checkpoint=False,
                    min_episodes_before_train=1,
                    max_updates=5,
                    finetune_cycles=0,
                    sleep_s=0.0,
                )
            )
            worker.curriculum.phase_budgets = {key: 1 for key in DEFAULT_UPDATES}
            worker.curriculum.finetune_cycles_total = 0
            for _ in range(5):
                worker.train_once()
            self.assertGreaterEqual(worker.updates, 1)
            self.assertNotEqual(worker.curriculum.phase, "bc")

    def test_finetune_cycles_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SharedReplayStore(tmp)
            trainer = BehaviorCloningTrainer()
            buffer = TrajectoryBuffer(8)
            frames = [calm_frame(time=float(t)) for t in range(2)]
            for index in range(2):
                ep = collect_bc_episode_with_features(trainer, frames, buffer, f"e{index}")
                ep.source = "selfplay"
                ep.policy_version = "u0"
                store.add_episode(ep)
            store.publish_checkpoint(trainer.substitute.state_dict(), "bc0")

            worker = LearnerWorker(
                LearnerConfig(
                    store_root=tmp,
                    start_phase="p6_hindsight",
                    require_bc_checkpoint=True,
                    min_episodes_before_train=1,
                    max_updates=30,
                    finetune_cycles=1,
                    finetune_steps_per_phase=1,
                    sleep_s=0.0,
                )
            )
            worker.curriculum.bc_ready = True
            worker.curriculum.phase_updates = 0
            worker.curriculum.phase_budgets = {key: 1 for key in DEFAULT_UPDATES}
            for _ in range(20):
                worker.train_once()
                if worker.curriculum.phase == "done":
                    break
            self.assertIn(worker.curriculum.phase, ("done", "p7"))
            ckpts = os.listdir(os.path.join(tmp, "checkpoints"))
            self.assertTrue(any(name.endswith(".pt") for name in ckpts))


class PredictorUpdateTest(unittest.TestCase):
    def test_predictor_uses_next_observation(self):
        from Agents.MyAgent.training.phase_updates import update_micro_ppo

        trainer = BehaviorCloningTrainer()
        buffer = TrajectoryBuffer(4)
        frames = [calm_frame(time=float(t)) for t in range(2)]
        collect_bc_episode_with_features(trainer, frames, buffer, "pred")
        steps = buffer.all_steps()
        self.assertIn("next_state", steps[0].teacher)
        stats = update_predictor(trainer.substitute, steps)
        self.assertGreater(stats["samples"], 0.0)
        self.assertNotIn("fallback_mse", update_micro_ppo(trainer.substitute, steps))
        self.assertEqual(update_micro_ppo(trainer.substitute, steps)["samples"], 0.0)

    def test_kinematic_step_moves_and_terminal_score(self):
        from Agents.MyAgent.agent import MicroAction
        from Agents.MyAgent.training.envs.kinematic_step import step_kinematics
        from Agents.MyAgent.training.outcomes import stamp_terminal

        frame = calm_frame()
        action = MicroAction(0.0, 0.0, 0.0, 0.0, False, "", np.array([0.0, 1.0, 0.0]), 300.0)
        nxt, info = step_kinematics(frame, action)
        self.assertGreater(nxt["ownship"]["position"][1], frame["ownship"]["position"][1])
        self.assertFalse(info["died"])
        episode = EpisodeRecord(
            "e", "p5_macro", "v", "selfplay",
            steps=[_step(team="Red")],
            meta={"winner": "Red", "scores": {"Red": 0.8, "Blue": 0.2}},
        )
        stamp_terminal(episode)
        self.assertAlmostEqual(episode.steps[0].events["team_reward"], 0.8)


if __name__ == "__main__":
    unittest.main()
