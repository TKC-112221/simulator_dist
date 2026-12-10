"""階層データフローの入出力と、ルールベース実装が一周することを確認する。"""

from __future__ import annotations

import unittest

import numpy as np

from Agents.MyAgent.agent import (
    CentralizedCritic,
    DangerIndexModel,
    EnemyWeaponCounter,
    MacroAgent,
    MicroAgent,
    StatePredictor,
    StaticThreatModel,
)
from Agents.MyAgent.agent import (
    TeamCommBus,
    build_pipeline,
    build_rule_based_pipeline,
    parse_step,
    RuleBasedCentralizedCritic,
    RuleBasedConfig,
    RuleBasedDangerIndexModel,
    RuleBasedEnemyWeaponCounter,
    RuleBasedMacroAgent,
    RuleBasedMicroAgent,
    RuleBasedStatePredictor,
    RuleBasedStaticThreatModel,
)
from Agents.MyAgent.agent import (
    COMM_COVER,
    MAX_ALLY_AIRCRAFT,
    MAX_ENEMY_AIRCRAFT,
    MAX_ENEMY_MISSILES,
    NUM_WEAPONS,
    POSE_DIM,
    TARGET_ENEMY_DIM,
    WEAPON_STATE_DIM,
    CommandVector,
    CommunicationVector,
    DangerOutput,
    ObservationHistory,
    StatePrediction,
    ThreatOutput,
)


def ownship(**overrides):
    payload = {
        "id": "own",
        "team": "Blue",
        "position": [0.0, 0.0, -10000.0],
        "velocity": [0.0, 300.0, 0.0],
        "forward": [0.0, 1.0, 0.0],
        "altitude": 10000.0,
        "remaining_missiles": 4,
        "initial_missiles": 4,
        "launchable": True,
        "flying_missiles": 0,
        "fuel_remaining": 2000.0,
        "alive": True,
    }
    payload.update(overrides)
    return payload


def history_from(frames) -> ObservationHistory:
    return ObservationHistory(tuple(parse_step(frame) for frame in frames))


def calm_frame(time=0.0, enemy_y=80000.0, own_id="own"):
    return {
        "time": time,
        "dt": 1.0,
        "team_forward": [0.0, 1.0, 0.0],
        "ownship": ownship(id=own_id),
        "enemies": [{
            "id": "bandit",
            "position": [0.0, enemy_y, -10000.0],
            "velocity": [0.0, -250.0, 0.0],
            "alive": True,
        }],
    }


def inbound_missile_frame(time=0.0, own_id="own"):
    frame = calm_frame(time=time, enemy_y=80000.0, own_id=own_id)
    frame["ownship"] = ownship(
        id=own_id,
        velocity=[250.0, 0.0, 0.0],
        forward=[1.0, 0.0, 0.0],
    )
    frame["enemy_missiles"] = [{
        "id": "fox",
        "range_known": True,
        "position": [8000.0, 0.0, -10000.0],
        "velocity": [-700.0, 0.0, 0.0],
        "observer_position": [0.0, 0.0, -10000.0],
        "direction": [1.0, 0.0, 0.0],
    }]
    return frame


class DataflowContractTest(unittest.TestCase):
    def test_rule_based_classes_inherit_the_dataflow_parents(self):
        pairs = (
            (RuleBasedEnemyWeaponCounter, EnemyWeaponCounter),
            (RuleBasedStatePredictor, StatePredictor),
            (RuleBasedStaticThreatModel, StaticThreatModel),
            (RuleBasedDangerIndexModel, DangerIndexModel),
            (RuleBasedMacroAgent, MacroAgent),
            (RuleBasedMicroAgent, MicroAgent),
            (RuleBasedCentralizedCritic, CentralizedCritic),
        )
        for implementation, parent in pairs:
            self.assertTrue(issubclass(implementation, parent))

    def test_component_io_on_a_full_step(self):
        pipeline = build_rule_based_pipeline()
        step = pipeline.step(history_from([calm_frame()]))

        self.assertEqual(step.weapon_count.enemy_ids, ("bandit",))
        self.assertEqual(step.weapon_count.remaining.tolist(), [4.0])
        self.assertAlmostEqual(step.weapon_count.ratio[0], 1.0)
        self.assertEqual(step.weapon_count.team_remaining, 4)
        self.assertEqual(step.weapon_count.as_arrays()["ratio"].shape, (MAX_ENEMY_AIRCRAFT,))

        kinds = {entity.kind for entity in step.prediction.entities}
        self.assertEqual(kinds, {"ownship", "enemy"})
        self.assertEqual(step.prediction.as_arrays()["enemy_position"].shape, (MAX_ENEMY_AIRCRAFT, 3))
        self.assertEqual(step.prediction.as_arrays()["ally_mask"].shape, (MAX_ALLY_AIRCRAFT,))
        self.assertGreater(step.prediction.horizon_s, 0.0)
        self.assertEqual(step.threat.threat_index, 0.0)
        self.assertEqual(step.threat.as_arrays()["per_missile"].shape, (MAX_ENEMY_MISSILES,))

        self.assertEqual(len(step.danger_batch), 5)
        scalars = [item.aggressiveness_scalar for item in step.danger_batch]
        self.assertEqual(scalars, [-1.0, -0.5, 0.0, 0.5, 1.0])
        for item in step.danger_batch:
            self.assertGreaterEqual(item.danger_index, 0.0)
            self.assertLessEqual(item.danger_index, 1.0)

        self.assertEqual(step.macro.command.target_pose.shape, (POSE_DIM,))
        self.assertEqual(step.macro.command.target_enemy.shape, (TARGET_ENEMY_DIM,))
        self.assertEqual(step.macro.command.weapon_permit.shape, (NUM_WEAPONS,))
        self.assertGreater(step.macro.command.aggressiveness_scalar, 0.0)
        self.assertEqual(step.macro.communication.values.shape, (8,))
        self.assertEqual(step.macro.communication.source_id, "own")
        self.assertEqual(step.feedback_out.weapon_state.shape, (WEAPON_STATE_DIM,))
        self.assertEqual(pipeline.macro.last_intent, "APPROACH")

        action = step.action.as_arrays()["attitude_accel"]
        self.assertEqual(action.shape, (4,))
        self.assertTrue(np.all(np.abs(action) <= 1.0))
        self.assertAlmostEqual(float(np.linalg.norm(step.action.desired_direction)), 1.0, places=5)
        self.assertFalse(step.action.launch)

        value = pipeline.centralized_value([step])
        self.assertTrue(np.isfinite(value))

    def test_new_missile_decrements_once_and_redetection_does_not(self):
        counter = RuleBasedEnemyWeaponCounter(RuleBasedConfig())
        frames = [
            {
                "time": 0.0,
                "ownship": ownship(),
                "enemies": [
                    {"id": "e1", "position": [0.0, 0.0, -10000.0], "velocity": [0.0, 0.0, 0.0]},
                    {"id": "e2", "position": [0.0, 1000.0, -10000.0], "velocity": [0.0, 0.0, 0.0]},
                ],
            },
            {
                "time": 1.0,
                "ownship": ownship(),
                "enemies": [
                    {"id": "e1", "position": [0.0, 0.0, -10000.0], "velocity": [0.0, 0.0, 0.0]},
                    {"id": "e2", "position": [0.0, 1000.0, -10000.0], "velocity": [0.0, 0.0, 0.0]},
                ],
                "enemy_missiles": [{
                    "id": "m-a",
                    "range_known": True,
                    "position": [0.0, 100.0, -10000.0],
                    "velocity": [100.0, 0.0, 0.0],
                    "observer_position": [0.0, -40000.0, -10000.0],
                    "direction": [0.0, 1.0, 0.0],
                }],
            },
        ]
        # 再検知: ID が変わっても外挿位置のゲート内なら新しい発射にしない。
        redetected = {
            "time": 2.0,
            "ownship": ownship(),
            "enemies": frames[1]["enemies"],
            "enemy_missiles": [{
                "id": "m-b",
                "range_known": True,
                "position": [100.0, 100.0, -10000.0],
                "velocity": [100.0, 0.0, 0.0],
                "observer_position": [0.0, -40000.0, -10000.0],
                "direction": [0.0, 1.0, 0.0],
            }],
        }
        # 新規: ゲートの外。
        fresh = {
            "time": 2.0,
            "ownship": ownship(),
            "enemies": frames[1]["enemies"],
            "enemy_missiles": [{
                "id": "m-far",
                "range_known": True,
                "position": [20000.0, 100.0, -10000.0],
                "velocity": [0.0, 0.0, 0.0],
                "observer_position": [0.0, -40000.0, -10000.0],
                "direction": [1.0, 0.0, 0.0],
            }],
        }
        once = counter.step(history_from(frames), None)
        self.assertEqual(once.team_remaining, 7)
        self.assertEqual(dict(zip(once.enemy_ids, once.remaining.tolist()))["e1"], 3.0)
        self.assertEqual(dict(zip(once.enemy_ids, once.remaining.tolist()))["e2"], 4.0)

        again = counter.step(history_from(frames + [redetected]), once)
        self.assertEqual(again.team_remaining, 7)

        twice = counter.step(history_from(frames + [fresh]), once)
        self.assertEqual(twice.team_remaining, 6)

    def test_threat_is_high_only_on_a_collision_course(self):
        pipeline = build_rule_based_pipeline()
        hot = pipeline.step(history_from([inbound_missile_frame()]))
        self.assertGreater(hot.threat.threat_index, 0.45)
        self.assertEqual(pipeline.macro.last_intent, "EVADE")
        self.assertLessEqual(hot.macro.command.aggressiveness_scalar, 0.0)
        self.assertEqual(hot.macro.command.weapon_permit[0], 0.0)
        self.assertEqual(float(hot.macro.communication.values[COMM_COVER]), 1.0)
        self.assertFalse(hot.action.launch)
        cold_frame = inbound_missile_frame()
        cold_frame["enemy_missiles"][0]["velocity"] = [200.0, 0.0, 0.0]
        cold_frame["enemy_missiles"][0]["position"] = [40000.0, 20000.0, -10000.0]
        cold_pipeline = build_rule_based_pipeline()
        cold = cold_pipeline.step(history_from([cold_frame]))
        self.assertLess(cold.threat.threat_index, 0.15)
        self.assertEqual(cold_pipeline.macro.last_intent, "APPROACH")

    def test_danger_rises_with_aggressiveness_and_confidence(self):
        model = RuleBasedDangerIndexModel(RuleBasedConfig())
        observation = history_from([inbound_missile_frame()]).latest
        prediction = RuleBasedStatePredictor(RuleBasedConfig()).predict(history_from([inbound_missile_frame()]))
        threat = ThreatOutput(0.8, (("fox", 0.8),), 10000.0)
        low = model.evaluate(observation, prediction, threat, -1.0)
        mid = model.evaluate(observation, prediction, threat, 0.0)
        high = model.evaluate(observation, prediction, threat, 1.0)
        self.assertLessEqual(low.danger_index, mid.danger_index)
        self.assertLessEqual(mid.danger_index, high.danger_index)
        self.assertLess(low.danger_index, high.danger_index)

        unsure = StatePrediction(
            horizon_s=1.0,
            entities=prediction.entities,
            enemy_energy_total=prediction.enemy_energy_total,
            enemy_missile_energy_total=prediction.enemy_missile_energy_total,
            mean_confidence=0.1,
        )
        certain = StatePrediction(
            horizon_s=1.0,
            entities=prediction.entities,
            enemy_energy_total=prediction.enemy_energy_total,
            enemy_missile_energy_total=prediction.enemy_missile_energy_total,
            mean_confidence=1.0,
        )
        unsure_danger = model.evaluate(observation, unsure, threat, 1.0)
        certain_danger = model.evaluate(observation, certain, threat, 1.0)
        self.assertLess(unsure_danger.danger_index, certain_danger.danger_index)

    def test_micro_fires_only_when_the_macro_permits_and_the_nose_is_on_target(self):
        micro = RuleBasedMicroAgent(RuleBasedConfig())
        frame = calm_frame(enemy_y=23000.0)
        frame["ownship"] = ownship(velocity=[0.0, 300.0, 0.0], forward=[0.0, 1.0, 0.0])
        observation = parse_step(frame)
        prediction = RuleBasedStatePredictor(RuleBasedConfig()).predict(history_from([frame]))
        danger = DangerOutput(0.1, 0.75)
        toward = np.array([0.0, 1.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0])
        pose = np.array([0.0, 23000.0, -10000.0, 0.0, 300.0, 0.0])
        denied = CommandVector(pose, toward, 0.75, np.array([0.0]))
        allowed = CommandVector(pose, toward, 0.75, np.array([1.0]))
        self.assertFalse(micro.act(observation, prediction, danger, denied).launch)
        fired = micro.act(observation, prediction, danger, allowed)
        self.assertTrue(fired.launch)
        self.assertEqual(fired.target_id, "bandit")

        pipeline = build_rule_based_pipeline()
        step = pipeline.step(history_from([frame]))
        self.assertEqual(pipeline.macro.last_intent, "APPROACH")
        self.assertEqual(step.macro.command.weapon_permit[0], 1.0)
        self.assertTrue(step.action.launch)

    def test_feedback_from_one_step_is_the_next_macro_input(self):
        pipeline = build_rule_based_pipeline()
        first = pipeline.step(history_from([calm_frame(0.0)]))
        second = pipeline.step(history_from([calm_frame(0.0), calm_frame(1.0, enemy_y=79000.0)]))
        self.assertAlmostEqual(second.feedback_in.danger_index, first.feedback_out.danger_index)
        self.assertTrue(np.allclose(second.feedback_in.weapon_state, first.feedback_out.weapon_state))
        self.assertAlmostEqual(second.feedback_in.energy_state, first.feedback_out.energy_state)

    def test_ally_communication_is_shared_on_the_next_step(self):
        bus = TeamCommBus()
        leader = build_rule_based_pipeline()
        wingman = build_rule_based_pipeline()
        bus.begin_step(0.0)
        lead_step = leader.step(history_from([inbound_missile_frame(own_id="lead")]))
        bus.publish("Blue", lead_step.macro.communication)
        same_step = wingman.step(
            history_from([calm_frame(own_id="wing")]),
            bus.read("Blue", "wing"),
        )
        self.assertEqual(same_step.ally_comms, ())
        bus.begin_step(1.0)
        wing_step = wingman.step(
            history_from([calm_frame(time=1.0, own_id="wing")]),
            bus.read("Blue", "wing"),
        )
        self.assertEqual(len(wing_step.ally_comms), 1)
        self.assertEqual(wing_step.ally_comms[0].source_id, "lead")
        self.assertEqual(float(wing_step.ally_comms[0].values[COMM_COVER]), 1.0)

    def test_unknown_range_missile_is_placed_along_the_bearing(self):
        observation = parse_step({
            "ownship": ownship(),
            "enemy_missiles": [{
                "id": "mws",
                "range_known": False,
                "observer_position": [0.0, 0.0, -10000.0],
                "direction": [1.0, 0.0, 0.0],
                "assumed_range": 20000.0,
                "assumed_speed": 800.0,
            }],
        })
        missile = observation.enemy_missiles[0]
        self.assertFalse(missile.range_known)
        self.assertTrue(np.allclose(missile.position, [20000.0, 0.0, -10000.0]))
        self.assertTrue(np.allclose(missile.velocity, [-800.0, 0.0, 0.0]))

    def test_several_steps_and_component_swap_do_not_break_the_flow(self):
        sentinel = RuleBasedMacroAgent(RuleBasedConfig())
        pipeline = build_pipeline(macro=sentinel)
        self.assertIs(pipeline.macro, sentinel)
        frames = []
        for index in range(6):
            frames.append(calm_frame(time=float(index), enemy_y=80000.0 - 3000.0 * index))
            step = pipeline.step(history_from(frames))
            self.assertTrue(np.isfinite(step.threat.threat_index))
            self.assertTrue(np.isfinite(step.action.desired_speed))
            self.assertGreaterEqual(step.macro.command.aggressiveness_scalar, -1.0)
            self.assertLessEqual(step.macro.command.aggressiveness_scalar, 1.0)
        self.assertTrue(np.isfinite(pipeline.centralized_value([step])))

    def test_empty_scene_stays_inside_the_contract(self):
        pipeline = build_rule_based_pipeline()
        step = pipeline.step(history_from([{"time": 0.0, "ownship": ownship()}]))
        self.assertEqual(step.weapon_count.team_remaining, 0)
        self.assertEqual(step.threat.threat_index, 0.0)
        self.assertEqual(step.macro.command.weapon_permit[0], 0.0)
        self.assertFalse(step.action.launch)
        self.assertEqual(pipeline.macro.last_intent, "ADVANCE")
        aim = step.action.desired_direction
        self.assertGreater(float(np.dot(aim[:2], np.array([0.0, 1.0]))), 0.5)
        pitch_deg = float(np.degrees(np.arctan2(-aim[2], max(np.hypot(aim[0], aim[1]), 1e-6))))
        self.assertLessEqual(abs(pitch_deg), 10.0 + 1e-6)

    def test_heading_change_is_limited_to_one_step(self):
        # 初期針路が陣営前方と逆でも、1 秒で回す方位は cmdDeltaAzLimit（45°）まで。
        frame = {
            "time": 0.0,
            "team_forward": [0.0, 1.0, 0.0],
            "ownship": ownship(velocity=[0.0, -300.0, 0.0], forward=[0.0, -1.0, 0.0]),
        }
        step = build_rule_based_pipeline().step(history_from([frame]))
        aim = step.action.desired_direction
        current = np.array([0.0, -1.0])
        horizontal = aim[:2] / max(np.linalg.norm(aim[:2]), 1e-6)
        turned = float(np.degrees(np.arccos(np.clip(np.dot(horizontal, current), -1.0, 1.0))))
        self.assertLess(turned, 50.0)
        self.assertGreater(float(np.dot(horizontal, np.array([0.0, 1.0]))), float(np.dot(current, np.array([0.0, 1.0]))))

    def test_identical_timestamps_do_not_explode_the_prediction(self):
        frames = []
        for index in range(3):
            frames.append({
                "time": 0.0,
                "dt": 1.0,
                "team_forward": [0.0, 1.0, 0.0],
                "ownship": ownship(
                    position=[0.0, 300.0 * index, -10000.0],
                    velocity=[0.0, 300.0 + 10.0 * index, 0.0],
                ),
            })
        own = RuleBasedStatePredictor(RuleBasedConfig()).predict(history_from(frames)).of_kind("ownship")[0]
        # 現在 y=600, v=320, a=10 なら 1 秒後は 925 付近。時刻差分 0 を 1ms と誤ると数千 m 飛ぶ。
        self.assertLess(abs(float(own.position[1]) - 925.0), 50.0)

    def test_ammo_survives_after_the_launch_leaves_the_window(self):
        counter = RuleBasedEnemyWeaponCounter(RuleBasedConfig())
        enemies = [{"id": "e1", "position": [0.0, 0.0, -10000.0], "velocity": [0.0, 0.0, 0.0]}]
        frames = []
        previous = None
        for time in range(12):
            frame = {"time": float(time), "ownship": ownship(), "enemies": enemies}
            if time == 1:
                frame["enemy_missiles"] = [{
                    "id": "m-a",
                    "range_known": True,
                    "position": [0.0, 100.0, -10000.0],
                    "velocity": [100.0, 0.0, 0.0],
                    "observer_position": [0.0, -40000.0, -10000.0],
                    "direction": [0.0, 1.0, 0.0],
                }]
            frames.append(frame)
            previous = counter.step(history_from(frames[-8:]), previous)
        self.assertEqual(previous.team_remaining, 3)

    def test_los_rate_lowers_threat_on_a_sliding_bearing(self):
        hot = build_rule_based_pipeline().step(history_from([inbound_missile_frame()]))
        sliding = inbound_missile_frame()
        sliding["enemy_missiles"][0]["direction_rate"] = [0.0, 1.0, 0.0]
        cold = build_rule_based_pipeline().step(history_from([sliding]))
        self.assertGreater(hot.threat.threat_index, cold.threat.threat_index + 0.2)

    def test_candidate_command_changes_the_one_second_prediction(self):
        predictor = RuleBasedStatePredictor(RuleBasedConfig())
        history = history_from([calm_frame()])
        base = predictor.predict(history).of_kind("ownship")[0]
        command = CommandVector(
            np.array([500.0, 0.0, -10000.0, 400.0, 0.0, 0.0]),
            np.zeros(TARGET_ENEMY_DIM),
            0.0,
            np.zeros(NUM_WEAPONS),
        )
        moved = predictor.predict(history, command=command).of_kind("ownship")[0]
        self.assertGreater(float(moved.position[0]), float(base.position[0]) + 200.0)

    def test_low_energy_feedback_reduces_aggressiveness(self):
        from Agents.MyAgent.agent import FeedbackVector

        pipeline = build_rule_based_pipeline()
        first = pipeline.step(history_from([calm_frame()]))
        self.assertGreater(first.macro.command.aggressiveness_scalar, 0.15)
        weapon = np.zeros(WEAPON_STATE_DIM)
        weapon[0] = 0.5
        pipeline._feedback = FeedbackVector(0.0, weapon, 0.1)
        second = pipeline.step(history_from([calm_frame(time=1.0)]))
        self.assertLessEqual(second.macro.command.aggressiveness_scalar, 0.15)

    def test_comm_bus_gives_every_aircraft_the_previous_step(self):
        from Agents.MyAgent.agent import COMM_BUS, COMM_DIM

        COMM_BUS.reset()
        first = CommunicationVector("a", np.ones(COMM_DIM))
        second = CommunicationVector("b", np.full(COMM_DIM, 0.25))
        COMM_BUS.begin_step(0.0)
        self.assertEqual(COMM_BUS.read("Blue", "b"), ())
        COMM_BUS.publish("Blue", first)
        COMM_BUS.begin_step(0.0)
        self.assertEqual(COMM_BUS.read("Blue", "b"), ())
        COMM_BUS.publish("Blue", second)
        COMM_BUS.begin_step(1.0)
        seen_by_first = COMM_BUS.read("Blue", "a")
        seen_by_second = COMM_BUS.read("Blue", "b")
        self.assertEqual([item.source_id for item in seen_by_first], ["b"])
        self.assertEqual([item.source_id for item in seen_by_second], ["a"])
        COMM_BUS.reset()

    def test_missing_target_pose_holds_the_current_velocity(self):
        observation = parse_step(calm_frame())
        command = CommandVector(
            np.array([80000.0, 0.0, -10000.0, 300.0, 0.0, 0.0]),
            np.zeros(TARGET_ENEMY_DIM),
            1.0,
            np.zeros(NUM_WEAPONS),
            has_target_pose=False,
        )
        action = RuleBasedMicroAgent(RuleBasedConfig()).act(
            observation,
            StatePrediction(1.0, (), 0.0, 0.0, 0.0),
            DangerOutput(0.0, 1.0),
            command,
        )
        self.assertGreater(abs(float(action.desired_direction[1])), abs(float(action.desired_direction[0])))


if __name__ == "__main__":
    unittest.main()
