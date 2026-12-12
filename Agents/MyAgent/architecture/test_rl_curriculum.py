"""BC→RL curriculum・PPO・freeze・P7 周回の単体テスト。"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import torch

from Agents.MyAgent.agent import FENCE_DIM, MACRO_OUTPUT_DIM, MICRO_OUTPUT_DIM, LearnedSubstitute, step_dim
from Agents.MyAgent.architecture.test_dataflow import calm_frame
from Agents.MyAgent.training.bc import BehaviorCloningTrainer, collect_bc_episode_with_features
from Agents.MyAgent.training.curriculum import (
    DEFAULT_UPDATES,
    FREEZE_MAP,
    CurriculumState,
    advance,
    apply_freeze,
    apply_micro_follow_gate,
    consider_progress,
    load_curriculum,
    micro_follow_met,
    publish_curriculum,
    resolve_finetune_cycles,
    stage_metric,
)
from Agents.MyAgent.training.envs.missile_evasion import build_evasion_frames
from Agents.MyAgent.training.envs.scripted_micro import build_scripted_command, mutate_frames_for_phase
from Agents.MyAgent.training.finetune import configure_finetune
from Agents.MyAgent.training.hindsight import (
    augment_episode,
    asymmetric_chunk_loss,
    best_chunk_targets,
    expand_with_hindsight,
    prepare_phase6_batch,
    transform_encoded_step,
    transform_macro_action,
)
from Agents.MyAgent.training.learner_worker import LearnerConfig, LearnerWorker
from Agents.MyAgent.training.phase_updates import update_macro_ppo, update_predictor
from Agents.MyAgent.training.ppo import compute_gae, ppo_policy_loss
from Agents.MyAgent.training.recording import EpisodeRecord, StepRecord, TrajectoryBuffer
from Agents.MyAgent.training.rl_policy import DiagonalGaussianHead, StochasticMicroPolicy, as_tensor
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

    def test_progress_waits_until_the_stage_stops_improving(self):
        state = CurriculumState(phase="bc")
        reason = "warmup"
        for loss in (1.0, 0.8, 0.6, 0.4, 0.3, 0.2):
            ready, reason = consider_progress(
                state,
                loss,
                higher=False,
                patience=3,
                min_updates=6,
                relative_tol=0.02,
                abs_tol=1e-4,
                max_updates=100,
            )
            state = advance(state, ready=ready)
        self.assertEqual(reason, "improving")
        self.assertEqual(state.phase, "bc")

        promoted = None
        for _ in range(8):
            ready, reason = consider_progress(
                state,
                0.2,
                higher=False,
                patience=3,
                min_updates=6,
                relative_tol=0.02,
                abs_tol=1e-4,
                max_updates=100,
            )
            state = advance(state, ready=ready)
            if state.phase != "bc":
                promoted = reason
                break
        self.assertEqual(promoted, "plateau")
        self.assertEqual(state.phase, "p0_predictor")

    def test_progress_cap_moves_on_even_while_improving(self):
        state = CurriculumState(phase="p1_micro")
        ready, reason = consider_progress(
            state,
            1.0,
            higher=True,
            patience=5,
            min_updates=10,
            relative_tol=0.02,
            abs_tol=1e-3,
            max_updates=1,
        )
        state = advance(state, ready=ready)
        self.assertEqual(reason, "cap")
        self.assertEqual(state.phase, "p2_micro")

    def test_micro_stage_tracks_command_follow(self):
        value, higher = stage_metric(
            "p1_micro",
            {"samples": 8.0, "mean_return": 1.95, "follow_heading_deg": 74.0, "follow_speed_mps": 120.0},
        )
        self.assertFalse(higher)
        self.assertGreater(value, 2.0)
        self.assertFalse(micro_follow_met({"follow_heading_deg": 74.0, "follow_speed_mps": 120.0}))
        self.assertTrue(micro_follow_met({"follow_heading_deg": 12.0, "follow_speed_mps": 18.0}))
        self.assertIsNone(micro_follow_met({"mean_return": 1.95}))

    def test_micro_budget_waits_for_the_follow_gate(self):
        stats = {"samples": 32.0, "follow_heading_deg": 74.0, "follow_speed_mps": 120.0}
        ready, reason = apply_micro_follow_gate(
            "p1_micro", stats, None, "budget", phase_updates=39, budget=40, cap=160
        )
        self.assertFalse(ready)
        self.assertEqual(reason, "follow")
        ready, reason = apply_micro_follow_gate(
            "p1_micro", stats, True, "plateau", phase_updates=10, budget=40, cap=160
        )
        self.assertFalse(ready)
        self.assertEqual(reason, "follow")
        ready, reason = apply_micro_follow_gate(
            "p1_micro",
            {"samples": 32.0, "follow_heading_deg": 10.0, "follow_speed_mps": 12.0},
            None,
            "budget",
            phase_updates=39,
            budget=40,
            cap=160,
        )
        self.assertIsNone(ready)
        ready, reason = apply_micro_follow_gate(
            "p1_micro", stats, None, "budget", phase_updates=159, budget=40, cap=160
        )
        self.assertTrue(ready)
        self.assertEqual(reason, "cap")
        ready, reason = apply_micro_follow_gate(
            "p5_macro", stats, True, "plateau", phase_updates=39, budget=40, cap=160
        )
        self.assertTrue(ready)
        self.assertEqual(reason, "plateau")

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
    def test_augment_rotates_pose_heading_and_action(self):
        ep = EpisodeRecord("e", "p6", "v", "selfplay", steps=[_step(command_pose=[1, 0, 0, 0, 1, 0])])
        out = expand_with_hindsight([ep])
        self.assertEqual(len(out), 4)
        yaw = next(item for item in out if item.meta.get("hindsight") == "yaw90")
        pose = yaw.steps[0].command_pose
        self.assertAlmostEqual(pose[0], 0.0)
        self.assertAlmostEqual(pose[1], 1.0)
        self.assertAlmostEqual(pose[3], -1.0)

        encoded = np.zeros(step_dim())
        encoded[2] = 1.0
        encoded[-FENCE_DIM - 3] = 1.0
        rotated = transform_encoded_step(encoded, "yaw90")
        self.assertAlmostEqual(rotated[1], 1.0)
        self.assertAlmostEqual(rotated[2], 0.0)
        self.assertAlmostEqual(rotated[-FENCE_DIM - 3], 0.0)
        self.assertAlmostEqual(rotated[-FENCE_DIM - 2], 1.0)
        mirrored = transform_encoded_step(encoded, "mirror")
        self.assertAlmostEqual(mirrored[2], -1.0)
        self.assertTrue(np.allclose(transform_encoded_step(mirrored, "mirror"), encoded))

        action = np.zeros(MACRO_OUTPUT_DIM)
        action[0] = 1.0
        action[14] = 0.4
        turned = transform_macro_action(action, "yaw90")
        self.assertAlmostEqual(turned[0], 0.0)
        self.assertAlmostEqual(turned[1], 1.0)
        self.assertAlmostEqual(turned[14], 0.4)

    def test_phase6_batch_splits_actor_by_source(self):
        rule = EpisodeRecord("r", "p6", "v", "rule", steps=[_step()])
        play = EpisodeRecord("s", "p6", "v", "selfplay", steps=[_step(command_pose=[1, 0, 0, 0, 1, 0])])
        batch = prepare_phase6_batch([rule, play])
        self.assertEqual(len(batch), 8)
        for episode in batch:
            flag = 0.0 if episode.source == "rule" else 1.0
            for step in episode.steps:
                self.assertEqual(step.events["train_actor"], flag)
                self.assertEqual(step.events["trajectory_id"], episode.episode_id)

    def test_rule_augmentation_updates_critic_only(self):
        events = {
            "action_raw": [0.0] * MACRO_OUTPUT_DIM,
            "log_prob": -1.0,
            "team_reward": 1.0,
            "done": True,
            "trajectory_id": "rule-1",
            "train_actor": 0.0,
        }
        stats = update_macro_ppo(LearnedSubstitute(), [_step(events=events)], update_actor=True)
        self.assertGreater(stats["samples"], 0.0)
        self.assertEqual(stats["policy_loss"], 0.0)
        self.assertEqual(stats["entropy"], 0.0)

        events["train_actor"] = 1.0
        events["hindsight_augmented"] = 1.0
        events["trajectory_id"] = "play-1"
        played = update_macro_ppo(LearnedSubstitute(), [_step(events=events)], update_actor=True)
        self.assertNotEqual(played["entropy"], 0.0)

    def test_doctrine_macro_does_not_train_the_actor(self):
        from Agents.MyAgent.agent import macro_feature_dim

        substitute = LearnedSubstitute()
        width = macro_feature_dim(len(substitute.macro.config.aggressiveness_grid))
        unlabeled = _step(
            events={"viewpoint": "tactic", "imitate_macro": 1.0, "team_reward": 0.0},
            teacher={"macro": [0.25] * MACRO_OUTPUT_DIM},
            features={"macro": [0.0] * width, "macro_comms": []},
        )
        before = [param.detach().clone() for param in substitute.macro.parameters()]
        stats = update_macro_ppo(substitute, [unlabeled], update_actor=True)
        self.assertEqual(stats["samples"], 0.0)
        self.assertEqual(stats["policy_loss"], 0.0)
        self.assertTrue(all(torch.equal(left, right.detach()) for left, right in zip(before, substitute.macro.parameters())))

        scored = _step(
            events={
                "viewpoint": "tactic",
                "team_reward": 1.0,
                "done": True,
                "train_actor": 1.0,
                "action_raw": [0.7] * MACRO_OUTPUT_DIM,
                "log_prob": -1.0,
            },
            teacher={"macro": [0.7] * MACRO_OUTPUT_DIM},
            features={"macro": [0.1] * width, "macro_comms": []},
        )
        macro_before = [param.detach().clone() for param in substitute.macro.parameters()]
        critic_before = [param.detach().clone() for param in substitute.critic.parameters()]
        scored_stats = update_macro_ppo(substitute, [scored], update_actor=True)
        self.assertGreater(scored_stats["samples"], 0.0)
        self.assertEqual(scored_stats["policy_loss"], 0.0)
        self.assertEqual(scored_stats["entropy"], 0.0)
        self.assertTrue(all(
            torch.equal(left, right.detach())
            for left, right in zip(macro_before, substitute.macro.parameters())
        ))
        self.assertTrue(any(
            not torch.equal(left, right.detach())
            for left, right in zip(critic_before, substitute.critic.parameters())
        ))

    def test_recorded_features_rotate_and_restore(self):
        trainer = BehaviorCloningTrainer()
        buffer = TrajectoryBuffer(2)
        episode = collect_bc_episode_with_features(
            trainer, [calm_frame(time=0.0), calm_frame(time=1.0)], buffer, "live"
        )
        rotated = augment_episode(episode, "yaw90")
        for key in ("macro", "micro", "history", "danger", "history_seq"):
            original = np.asarray(episode.steps[0].features[key], dtype=np.float64)
            turned = np.asarray(rotated.steps[0].features[key], dtype=np.float64)
            self.assertEqual(original.shape, turned.shape, key)
            self.assertGreater(original.size, 0, key)
            self.assertFalse(np.allclose(original, turned), key)
        restored = augment_episode(augment_episode(episode, "yaw180"), "yaw180")
        for key in ("macro", "micro", "history", "danger", "history_seq"):
            self.assertTrue(
                np.allclose(
                    np.asarray(episode.steps[0].features[key], dtype=np.float64),
                    np.asarray(restored.steps[0].features[key], dtype=np.float64),
                ),
                key,
            )

    def test_vge_select(self):
        sub = LearnedSubstitute()
        mean = np.zeros(24)
        feat = np.zeros(sub.critic.net.in_dim)
        chosen = select_vge_action(mean, sub.critic.net, feat, use_vge_prob=1.0, n=4, rng=np.random.default_rng(0))
        self.assertEqual(chosen.shape, (24,))

    def test_vge_follows_future_score_and_keeps_comms(self):
        class PreferFirst(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.in_dim = 4

            def forward(self, features):
                return features[..., :1]

        mean = np.zeros(24)
        mean[14:] = 0.4

        def feature_fn(candidate):
            return np.array([float(candidate[0]), 0.0, 0.0, 0.0])

        chosen = select_vge_action(
            mean,
            PreferFirst(),
            np.zeros(4),
            use_vge_prob=1.0,
            n=6,
            rng=np.random.default_rng(1),
            feature_fn=feature_fn,
        )
        self.assertAlmostEqual(float(chosen[0]), 1.0)
        self.assertTrue(np.allclose(chosen[14:], mean[14:]))

    def test_asymmetric_chunk_ignores_targets_below_value(self):
        rewards = np.array([0.0, 0.0, 1.0, 0.0])
        targets = best_chunk_targets(rewards, np.zeros(4), gamma=1.0, windows=(1, 2, 3))
        self.assertAlmostEqual(float(targets[0]), 1.0)
        self.assertEqual(asymmetric_chunk_loss([2.0], [1.0]), 0.0)
        self.assertGreater(asymmetric_chunk_loss([0.0], [1.0]), 0.0)

    def test_best_chunk_defaults_stay_local(self):
        rewards = np.zeros(100)
        rewards[-1] = 1.0
        values = np.zeros(100)
        local = best_chunk_targets(rewards, values, gamma=1.0)
        self.assertAlmostEqual(float(local[0]), 0.0)
        self.assertAlmostEqual(float(local[-11]), 0.0)
        self.assertAlmostEqual(float(local[-10]), 1.0)
        with_remainder = best_chunk_targets(rewards, values, gamma=1.0, include_remainder=True)
        self.assertAlmostEqual(float(with_remainder[0]), 1.0)

    def test_macro_std_keeps_a_floor(self):
        head = DiagonalGaussianHead(4, init_std=0.2)
        head.log_std.data.fill_(-20.0)
        scale = float(head.dist(torch.zeros(4)).scale.min().item())
        entropy = float(head.dist(torch.zeros(4)).entropy().sum().item())
        self.assertGreater(scale, 0.049)
        self.assertGreater(entropy, -10.0)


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

    def test_parallel_critic_trains_value_without_the_macro(self):
        from Agents.MyAgent.agent import macro_feature_dim

        with tempfile.TemporaryDirectory() as tmp:
            store = SharedReplayStore(tmp)
            width = macro_feature_dim(3)
            library = EpisodeRecord(
                "library",
                "p0_predictor",
                "doctrine-wall",
                "rule",
                steps=[_step(
                    events={"viewpoint": "tactic", "team_reward": 1.0, "done": True},
                    features={"macro": [0.2] * width, "macro_comms": []},
                )],
                meta={"collector": "doctrine-library"},
            )
            league = EpisodeRecord(
                "league",
                "p0_predictor",
                "rule-league-wall",
                "rule",
                steps=[_step(
                    events={
                        "viewpoint": "tactic",
                        "team_reward": 1.0,
                        "done": True,
                        "action_raw": [0.4] * MACRO_OUTPUT_DIM,
                        "log_prob": -1.0,
                    },
                    features={"macro": [0.2] * width, "macro_comms": []},
                )],
                meta={"winner": "Red", "scores": {"Red": 1.0, "Blue": 0.0}, "league": "rule"},
            )
            store.add_episode(library)
            worker = LearnerWorker(
                LearnerConfig(
                    store_root=tmp,
                    start_phase="p0_predictor",
                    require_bc_checkpoint=False,
                    min_episodes_before_train=1,
                    critic_batch_episodes=2,
                    tactical_advantage_batch=0,
                    sleep_s=0.0,
                )
            )
            worker.curriculum.phase = "p0_predictor"
            self.assertEqual(worker._parallel_critic_update(), {"critic_parallel_samples": 0.0})
            store.add_episode(league)
            macro_before = [param.detach().clone() for param in worker.substitute.macro.parameters()]
            critic_before = [param.detach().clone() for param in worker.substitute.critic.parameters()]
            stats = worker._parallel_critic_update()
            self.assertGreater(stats["critic_parallel_samples"], 0.0)
            self.assertTrue(all(
                torch.equal(left, right.detach())
                for left, right in zip(macro_before, worker.substitute.macro.parameters())
            ))
            self.assertTrue(any(
                not torch.equal(left, right.detach())
                for left, right in zip(critic_before, worker.substitute.critic.parameters())
            ))
            worker.curriculum.phase = "bc"
            self.assertEqual(worker._parallel_critic_update(), {})

    def test_tactical_advantage_critic_uses_symmetric_targets(self):
        from Agents.MyAgent.training.tactical_advantage_critic import (
            TacticalAdvantageCriticConfig,
            TacticalAdvantageCriticTrainer,
        )

        substitute = LearnedSubstitute()
        trainer = TacticalAdvantageCriticTrainer(
            substitute,
            TacticalAdvantageCriticConfig(batch_situations=2, frame_length=2, include_mirror=True),
        )
        high = trainer.advantage_target({"aggressiveness": 0.9})
        low = trainer.advantage_target({"aggressiveness": -0.25})
        self.assertGreater(high, 0.0)
        self.assertLess(low, 0.0)
        rows = trainer.build_batch(rng=np.random.default_rng(0))
        self.assertGreater(len(rows), 0)
        targets = [target for _feat, target, _meta in rows]
        self.assertTrue(any(value < 0.0 for value in targets))
        self.assertTrue(any(value > 0.0 for value in targets))
        macro_before = [param.detach().clone() for param in substitute.macro.parameters()]
        critic_before = [param.detach().clone() for param in substitute.critic.parameters()]
        stats = trainer.fit_rows(rows)
        self.assertGreater(stats["tactical_advantage_samples"], 0.0)
        self.assertTrue(all(
            torch.equal(left, right.detach())
            for left, right in zip(macro_before, substitute.macro.parameters())
        ))
        self.assertTrue(any(
            not torch.equal(left, right.detach())
            for left, right in zip(critic_before, substitute.critic.parameters())
        ))


class MicroFollowRewardTest(unittest.TestCase):
    def test_decoded_action_is_scored_against_the_command(self):
        from Agents.MyAgent.training.rewards import action_follow_errors, follow_match_reward

        command = np.array([320.0, 0.0, 0.0])
        matched = action_follow_errors(np.array([1.0, 0.0, 0.0]), 320.0, command)
        missed = action_follow_errors(np.array([0.0, 1.0, 0.0]), 200.0, command)
        self.assertAlmostEqual(matched[0], 0.0, places=5)
        self.assertAlmostEqual(matched[1], 0.0, places=5)
        self.assertAlmostEqual(missed[0], np.pi / 2.0, places=5)
        self.assertAlmostEqual(missed[1], 120.0, places=5)
        self.assertGreater(follow_match_reward(*matched), follow_match_reward(*missed) + 1.0)
        held = action_follow_errors(np.array([0.0, 1.0, 0.0]), 250.0, np.array([0.0, 250.0, 0.0]))
        self.assertAlmostEqual(held[0], 0.0, places=5)
        self.assertAlmostEqual(held[1], 0.0, places=5)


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

    def test_macro_rollout_keeps_log_prob(self):
        from Agents.MyAgent.agent import MACRO_OUTPUT_DIM, LearnedSubstitute
        from Agents.MyAgent.training.rollout import collect_macro_rl_episode

        buffer = TrajectoryBuffer(4)
        episode = collect_macro_rl_episode(
            LearnedSubstitute(),
            [calm_frame(time=0.0), calm_frame(time=1.0)],
            buffer,
            "macro",
            "p5_macro",
        )
        self.assertEqual(episode.source, "selfplay")
        self.assertGreater(len(episode.steps), 0)
        action = episode.steps[0].events["action_raw"]
        self.assertEqual(len(action), MACRO_OUTPUT_DIM)
        self.assertIn("log_prob", episode.steps[0].events)
        self.assertTrue(episode.steps[-1].events["done"])

    def test_danger_labels_and_saturated_head(self):
        import torch

        from Agents.MyAgent.agent import parse_step
        from Agents.MyAgent.training.bc import collect_bc_episode_with_features
        from Agents.MyAgent.training.outcomes import attach_future
        from Agents.MyAgent.training.phase_updates import update_danger

        trainer = BehaviorCloningTrainer()
        evasion = collect_bc_episode_with_features(
            trainer,
            build_evasion_frames(3, seed=1),
            TrajectoryBuffer(4),
            "danger",
        )
        self.assertGreater(float(evasion.steps[0].events["danger_label"]), 0.2)
        calm = collect_bc_episode_with_features(
            trainer,
            [calm_frame(time=0.0), calm_frame(time=1.0)],
            TrajectoryBuffer(4),
            "calm",
        )
        self.assertEqual(float(calm.steps[0].events["danger_label"]), 0.0)
        calm.steps[0].events["danger_label"] = 0.4
        attach_future(calm.steps[0], parse_step(calm_frame(time=0.0)), parse_step(calm_frame(time=1.0)))
        self.assertAlmostEqual(float(calm.steps[0].events["danger_label"]), 0.4)

        net = trainer.substitute.danger_model.net
        with torch.no_grad():
            net.head.bias.fill_(-8.0)
            net.flat_fallback.head.bias.fill_(-8.0)
        for step in evasion.steps:
            step.events["danger_label"] = 1.0
        before = float(net.head.bias.detach().mean())
        stats = update_danger(trainer.substitute, evasion.steps, lr=1.0)
        after = float(net.head.bias.detach().mean())
        self.assertGreater(stats["samples"], 0.0)
        self.assertGreater(stats["danger_loss"], 0.01)
        self.assertGreater(after, before)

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
