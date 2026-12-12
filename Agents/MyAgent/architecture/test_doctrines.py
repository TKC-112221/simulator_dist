"""ドクトリンの違いと、両陣営バッファの分割を確認する。"""

from __future__ import annotations

import tempfile
import unittest

from Agents.MyAgent.agent import build_rule_based_pipeline, config_for_doctrine
from Agents.MyAgent.architecture.test_dataflow import calm_frame, history_from, inbound_missile_frame, ownship
from Agents.MyAgent.doctrines import DOCTRINES
from Agents.MyAgent.training.collector import CollectorConfig, EpisodeCollector
from Agents.MyAgent.training.recording import EpisodeRecord, split_episode_by_team
from Agents.MyAgent.training.tactical_init import TacticalPool, build_offline_episode, spawn_group
from Agents.MyAgent.training.tactical_situations import tactical_situations
from Agents.MyAgent.architecture.test_parallel import _step


def _wing_frame(own_id: str, ally_ids: tuple[str, ...], enemy_y: float = 80000.0):
    frame = calm_frame(time=0.0, enemy_y=enemy_y, own_id=own_id)
    frame["ownship"] = ownship(id=own_id, position=[9000.0, 0.0, -10000.0])
    frame["allies"] = [
        {
            "id": ally_id,
            "position": [-9000.0 + 6000.0 * index, 0.0, -10000.0],
            "velocity": [0.0, 280.0, 0.0],
            "alive": True,
        }
        for index, ally_id in enumerate(ally_ids)
    ]
    return frame


class DoctrineCatalogTest(unittest.TestCase):
    def test_catalog_covers_formation_tactic_and_aggression(self):
        self.assertGreaterEqual(len(DOCTRINES), 12)
        self.assertGreaterEqual(len({item.formation for item in DOCTRINES}), 6)
        self.assertGreaterEqual(len({item.tactic for item in DOCTRINES}), 6)
        self.assertGreaterEqual(len({item.name for item in DOCTRINES}), 12)
        aggressions = [item.aggression for item in DOCTRINES]
        self.assertLess(min(aggressions), 0.2)
        self.assertGreater(max(aggressions), 0.9)

    def test_baseline_behavior_stays_when_no_doctrine_is_set(self):
        pipeline = build_rule_based_pipeline()
        stepped = pipeline.step(history_from([calm_frame()]))
        self.assertEqual(pipeline.macro.last_intent, "APPROACH")
        self.assertAlmostEqual(stepped.macro.command.aggressiveness_scalar, 0.75)

    def test_aggression_and_defense_differ(self):
        calm = history_from([calm_frame()])
        banzai = build_rule_based_pipeline(config_for_doctrine("banzai_merge"))
        sniper = build_rule_based_pipeline(config_for_doctrine("sniper_standoff"))
        banzai.step(calm)
        sniper.step(calm)
        self.assertEqual(banzai.macro.last_intent, "APPROACH")
        self.assertEqual(sniper.macro.last_intent, "APPROACH")
        self.assertGreater(banzai.macro.config.approach_aggression, 0.9)
        self.assertLess(sniper.macro.config.approach_aggression, 0.2)
        self.assertGreater(
            banzai.step(calm).macro.command.aggressiveness_scalar,
            sniper.step(history_from([calm_frame()])).macro.command.aggressiveness_scalar,
        )

        notch = build_rule_based_pipeline(config_for_doctrine("notch_defender"))
        notch.step(history_from([inbound_missile_frame()]))
        pressed = build_rule_based_pipeline(config_for_doctrine("banzai_merge"))
        pressed.step(history_from([inbound_missile_frame()]))
        self.assertEqual(notch.macro.last_intent, "NOTCH")
        self.assertNotEqual(pressed.macro.last_intent, "NOTCH")

    def test_pressing_doctrines_stay_in_and_defenders_do_not(self):
        from Agents.MyAgent.doctrines import classify_intent
        from Agents.MyAgent.training.curriculum import CurriculumState, learned_fights_ready

        shared = dict(
            aggression=0.7,
            threat=0.1,
            threat_evade=0.7,
            engagement=0.1,
            breaking=True,
            has_target=True,
            has_missile=False,
            slot=0,
            time=10.0,
            crank_until=-1.0,
            withdraw_until=-1.0,
            k_shoot=0.48,
            crank_hold_s=6.0,
            cold_wing=False,
        )
        commit_aggression, commit_intent, _, _ = classify_intent(tactic="commit", **shared)
        beam_aggression, beam_intent, _, _ = classify_intent(tactic="beam", **shared)
        self.assertEqual(commit_intent, "APPROACH")
        self.assertGreater(commit_aggression, 0.5)
        self.assertEqual(beam_intent, "BEAM")
        self.assertFalse(learned_fights_ready(None))
        self.assertFalse(learned_fights_ready(CurriculumState(phase="p1_micro")))
        self.assertTrue(learned_fights_ready(CurriculumState(phase="p5_macro")))

    def test_formations_aim_apart_and_altitudes_split(self):
        allies = ("ally-0", "ally-1", "ally-2")
        frame = _wing_frame("wing-3", allies)
        wall = build_rule_based_pipeline(config_for_doctrine("wall_commit")).step(history_from([frame]))
        pincer = build_rule_based_pipeline(config_for_doctrine("pincer_bracket")).step(history_from([frame]))
        self.assertGreater(abs(pincer.macro.command.target_pose[3]), abs(wall.macro.command.target_pose[3]))

        low = _wing_frame("a", ("b",))
        high = _wing_frame("b", ("a",))
        lead = build_rule_based_pipeline(config_for_doctrine("high_low_split")).step(history_from([low]))
        wing = build_rule_based_pipeline(config_for_doctrine("high_low_split")).step(history_from([high]))
        self.assertLess(lead.macro.command.target_pose[5], wing.macro.command.target_pose[5])

    def test_crank_follows_the_shot_and_drag_turns_cold(self):
        close = calm_frame(time=0.0, enemy_y=23000.0)
        later = calm_frame(time=1.0, enemy_y=22000.0)
        crank = build_rule_based_pipeline(config_for_doctrine("crank_shooter"))
        crank.step(history_from([close]))
        self.assertEqual(crank.macro.last_intent, "APPROACH")
        second = crank.step(history_from([close, later]))
        self.assertEqual(crank.macro.last_intent, "CRANK")
        self.assertGreater(abs(second.macro.command.target_pose[3]), 50.0)

        drag_frame = calm_frame(time=0.0, own_id="wing")
        drag_frame["allies"] = [{
            "id": "lead",
            "position": [0.0, 4000.0, -10000.0],
            "velocity": [0.0, 280.0, 0.0],
            "alive": True,
        }]
        drag = build_rule_based_pipeline(config_for_doctrine("drag_bait"))
        dragged = drag.step(history_from([drag_frame]))
        self.assertEqual(drag.macro.last_intent, "DRAG")
        self.assertLess(dragged.macro.command.target_pose[4], 0.0)

    def test_split_targets_assign_different_bandits(self):
        def frame(own_id: str, ally_id: str):
            payload = calm_frame(own_id=own_id)
            payload["allies"] = [{
                "id": ally_id,
                "position": [0.0, 0.0, -10000.0],
                "velocity": [0.0, 280.0, 0.0],
                "alive": True,
            }]
            payload["enemies"] = [
                {"id": "near", "position": [0.0, 30000.0, -10000.0], "velocity": [0.0, -200.0, 0.0], "alive": True},
                {"id": "far", "position": [0.0, 70000.0, -10000.0], "velocity": [0.0, -200.0, 0.0], "alive": True},
            ]
            return payload

        pipeline = build_rule_based_pipeline(config_for_doctrine("mutual_wall"))
        near_pick = pipeline.macro._split_target(history_from([frame("a", "b")]).latest, _EmptyPrediction())
        far_pick = pipeline.macro._split_target(history_from([frame("b", "a")]).latest, _EmptyPrediction())
        self.assertEqual(near_pick[0].entity_id, "near")
        self.assertEqual(far_pick[0].entity_id, "far")


class _EmptyPrediction:
    def of_kind(self, kind):
        del kind
        return ()


class BothSidesBufferTest(unittest.TestCase):
    def test_split_keeps_tactic_and_counter(self):
        episode = EpisodeRecord(
            episode_id="fight",
            phase="p5_macro",
            policy_version="mixed",
            source="selfplay",
            steps=[_step(team="Red", own_id="red-1"), _step(team="Blue", own_id="blue-1")],
        )
        pieces = split_episode_by_team(
            episode,
            {
                "Red": {
                    "source": "selfplay",
                    "policy_version": "u3",
                    "viewpoint": "counter",
                    "doctrine": "",
                    "opponent_doctrine": "wall_commit",
                },
                "Blue": {
                    "source": "rule",
                    "policy_version": "doctrine-wall_commit",
                    "viewpoint": "tactic",
                    "doctrine": "wall_commit",
                    "opponent_doctrine": "learner",
                    "formation": "wall",
                    "tactic": "commit",
                    "aggression": 0.55,
                },
            },
        )
        by_team = {piece.meta["team"]: piece for piece in pieces}
        self.assertEqual(by_team["Red"].source, "selfplay")
        self.assertEqual(by_team["Red"].meta["viewpoint"], "counter")
        self.assertEqual(by_team["Blue"].source, "rule")
        self.assertEqual(by_team["Blue"].meta["doctrine"], "wall_commit")
        self.assertEqual(by_team["Blue"].steps[0].team, "Blue")

    def test_library_records_every_doctrine_from_both_directions(self):
        with tempfile.TemporaryDirectory() as tmp:
            collector = EpisodeCollector(CollectorConfig(store_root=tmp, mode="offline", max_episodes=80))
            written = collector.collect_doctrine_library()
            self.assertGreaterEqual(written, 24)
            self.assertGreaterEqual(collector.store.count("rule"), 24)
            teams = set()
            names = set()
            for path in collector.store.list_paths("rule"):
                episode = collector.store.load_episode(path)
                teams.add(episode.meta.get("team"))
                names.add(episode.meta.get("doctrine"))
                self.assertEqual(episode.meta.get("viewpoint"), "tactic")
                self.assertTrue(episode.steps[0].teacher)
                self.assertIn("next_state", episode.steps[0].teacher)
            self.assertEqual(teams, {"Red", "Blue"})
            self.assertGreaterEqual(len(names), 12)

    def test_roster_swaps_sides_and_spawn_boxes_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            collector = EpisodeCollector(CollectorConfig(store_root=tmp))
            first = collector._next_roster()
            second = collector._next_roster()
        self.assertEqual(first["doctrine"], second["doctrine"])
        self.assertEqual(first["learner_color"], "Red")
        self.assertEqual(second["learner_color"], "Blue")
        self.assertNotEqual(first["opponent_color"], second["opponent_color"])
        wall = spawn_group("wall")
        trail = spawn_group("trail")
        self.assertGreater(wall["upper"]["pos"][0], trail["upper"]["pos"][0])
        wall_depth = wall["upper"]["pos"][1] - wall["lower"]["pos"][1]
        trail_depth = trail["upper"]["pos"][1] - trail["lower"]["pos"][1]
        self.assertGreater(trail_depth, wall_depth)
        self.assertIn("situation", first)
        self.assertNotEqual(first["situation"], second["situation"])
        spawned = collector._roster_scenario(first, "rule")
        self.assertEqual(len(spawned["fighters"]), 4)
        self.assertTrue(all(group["symmetric"] is False for group in spawned["fighters"]))
        self.assertGreaterEqual(len(TacticalPool.load("missing-does-not-exist.json").entries), 30)


class TacticalSituationTest(unittest.TestCase):
    def test_dozens_of_asymmetric_setups(self):
        rows = tactical_situations()
        self.assertGreaterEqual(len(rows), 30)
        self.assertEqual(len({item["name"] for item in rows}), len(rows))
        categories = {item["category"] for item in rows}
        self.assertTrue({"energy", "formation", "search", "postshot", "surround"} <= categories)
        for item in rows:
            self.assertEqual(len(item["fighters"]), 4)
            self.assertEqual(len(item["nominal"]), 4)
            slots = [group["asset_slots"][0] for group in item["fighters"]]
            self.assertEqual(slots, ["Fighter1", "Fighter2", "Fighter3", "Fighter4"])
            for group, ship in zip(item["fighters"], item["nominal"]):
                self.assertFalse(group["symmetric"])
                low, high = group["lower"], group["upper"]
                self.assertLessEqual(low["pos"][0], high["pos"][0])
                self.assertLessEqual(low["pos"][1], high["pos"][1])
                self.assertLessEqual(low["vel"], high["vel"])
                self.assertLessEqual(low["heading"], high["heading"])
                self.assertGreaterEqual(low["vel"], 200.0)
                self.assertLessEqual(high["vel"], 360.0)
                self.assertAlmostEqual(low["pos"][2], ship["z"] - abs(low["pos"][2] - ship["z"]), places=3)

        def named(name):
            return next(item for item in rows if item["name"] == name)

        ladder = named("energy_ladder")
        speeds = [ship["speed"] for ship in ladder["nominal"]]
        alts = [ship["alt"] for ship in ladder["nominal"]]
        self.assertGreater(max(speeds) - min(speeds), 60.0)
        self.assertGreater(max(alts) - min(alts), 6000.0)

        wide = named("search_wide_abreast")
        xs = [ship["x"] for ship in wide["nominal"]]
        self.assertGreater(max(xs) - min(xs), 80000.0)

        crank = named("postshot_crank_right")
        self.assertGreater(min(abs(ship["heading"] - 180.0) for ship in crank["nominal"]), 40.0)
        self.assertLess(max(ship["y"] for ship in crank["nominal"]), 30000.0)

        ring = named("surround_northeast_arc")
        for ship in ring["nominal"]:
            radius = (ship["x"] ** 2 + ship["y"] ** 2) ** 0.5
            self.assertGreater(radius, 25000.0)
            head = math_heading_velocity(ship["heading"], ship["speed"])
            self.assertLess(ship["x"] * head[0] + ship["y"] * head[1], 0.0)

        frames = build_offline_episode(named("postshot_beam_notch"), length=2)
        self.assertEqual(len(frames), 2)
        self.assertEqual(len(frames[0]["enemies"]), 4)
        self.assertEqual(len(frames[0]["allies"]), 3)


def math_heading_velocity(heading: float, speed: float) -> tuple[float, float]:
    import math

    rad = math.radians(heading)
    return speed * math.sin(rad), speed * math.cos(rad)


if __name__ == "__main__":
    unittest.main()
