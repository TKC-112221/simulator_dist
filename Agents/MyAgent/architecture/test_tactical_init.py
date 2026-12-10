"""戦術的初期化のプール・配置差し替え・開始アグレッシブネス。"""

from __future__ import annotations

import os
import tempfile
import unittest

from Agents.MyAgent.agent import parse_step
from Agents.MyAgent.training.tactical_init import (
    TacticalPool,
    apply_tactical_scenario,
    build_offline_episode,
    clear_opening_aggressiveness,
    fighter_groups,
    opening_aggressiveness,
    set_opening_aggressiveness,
)
from Agents.MyAgent.training.tactical_situations import situation_by_name, tactical_situations


class TacticalInitTest(unittest.TestCase):
    def tearDown(self):
        clear_opening_aggressiveness()

    def test_default_pool_uses_the_asymmetric_situations(self):
        pool = TacticalPool.load(os.path.join(tempfile.gettempdir(), "tactical-pool-missing.json"))
        names = [entry["name"] for entry in pool.entries]
        self.assertGreaterEqual(len(names), 30)
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names, [entry["name"] for entry in tactical_situations()])

    def test_situation_groups_keep_slot_order(self):
        crank = situation_by_name("postshot_crank_right")
        self.assertIsNotNone(crank)
        groups = fighter_groups(crank)
        self.assertEqual(
            [group["asset_slots"][0] for group in groups],
            ["Fighter1", "Fighter2", "Fighter3", "Fighter4"],
        )
        self.assertGreater(min(abs(ship["heading"] - 180.0) for ship in crank["nominal"]), 40.0)

    def test_apply_replaces_fighters_and_keeps_escort(self):
        match = {
            "initial_states": [
                {"type": "normal", "number": 4},
                {"type": "escorted", "number": 1, "vel": 250.0},
            ]
        }
        formation = situation_by_name("energy_high_fast_cap")
        self.assertTrue(apply_tactical_scenario(match, formation))
        self.assertEqual(match["initial_states"][-1]["type"], "escorted")
        self.assertEqual(len([item for item in match["initial_states"] if item["type"] == "normal"]), 4)
        self.assertFalse(apply_tactical_scenario({"initial_states": match["initial_states"]}, {"name": "random"}))

    def test_added_scenario_is_reloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tactical_pool.json")
            pool = TacticalPool.ensure(path)
            pool.add({
                "name": "wall",
                "aggressiveness": 0.1,
                "fighters": [{
                    "number": 1,
                    "type": "normal",
                    "asset_slots": ["Fighter1"],
                    "symmetric": False,
                    "lower": {"pos": [0, 90000, -10000], "vel": 250, "heading": 180},
                    "upper": {"pos": [0, 90000, -10000], "vel": 250, "heading": 180},
                }],
            })
            pool.save(path)
            loaded = TacticalPool.load(path)
            wall = next(entry for entry in loaded.entries if entry["name"] == "wall")
            self.assertEqual(len(fighter_groups(wall)), 1)
            self.assertEqual(fighter_groups(wall)[0]["lower"]["pos"][1], 90000)

    def test_offline_frames_match_the_scenario(self):
        crank = situation_by_name("postshot_crank_right")
        frames = build_offline_episode(crank, length=2)
        observation = parse_step(frames[0])
        self.assertEqual(len(frames), 2)
        self.assertEqual(len(observation.allies), 3)
        self.assertEqual(len(observation.enemies), 4)

    def test_opening_aggressiveness_holds_through_the_opening(self):
        set_opening_aggressiveness({"aggressiveness": -0.7, "fighters": [{}]})
        self.assertAlmostEqual(opening_aggressiveness(0.0), -0.7)
        self.assertAlmostEqual(opening_aggressiveness(25.0), -0.7)
        self.assertIsNone(opening_aggressiveness(25.1))
        clear_opening_aggressiveness()
        self.assertIsNone(opening_aggressiveness(0.0))
