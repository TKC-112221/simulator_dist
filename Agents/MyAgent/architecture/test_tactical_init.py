"""戦術的初期化の配置・プール・開始アグレッシブネス。"""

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
    four_fighters,
    opening_aggressiveness,
    set_opening_aggressiveness,
)


def _pool() -> TacticalPool:
    return TacticalPool.load(os.path.join(tempfile.gettempdir(), "tactical-pool-missing.json"))


class TacticalInitTest(unittest.TestCase):
    def tearDown(self):
        clear_opening_aggressiveness()

    def test_default_pool_has_the_planned_setups(self):
        names = [entry["name"] for entry in _pool().entries]
        self.assertEqual(names, ["formation", "decoy", "crank", "break", "random"])

    def test_decoy_leads_and_crank_is_offset(self):
        pool = _pool()
        decoy = next(entry for entry in pool.entries if entry["name"] == "decoy")
        fighters = four_fighters(decoy)
        lead = abs(fighters[0]["pos"][1])
        wing = min(abs(item["pos"][1]) for item in fighters[1:])
        self.assertLess(lead, wing)

        crank = next(entry for entry in pool.entries if entry["name"] == "crank")
        headings = [item["heading"] for item in four_fighters(crank)]
        self.assertTrue(all(abs(heading - 270.0) >= 40.0 for heading in headings))
        groups = fighter_groups(crank)
        self.assertEqual(
            [group["asset_slots"][0] for group in groups],
            ["Fighter1", "Fighter2", "Fighter3", "Fighter4"],
        )

    def test_apply_replaces_fighters_and_keeps_escort(self):
        match = {
            "initial_states": [
                {"type": "normal", "number": 4},
                {"type": "escorted", "number": 1, "vel": 250.0},
            ]
        }
        formation = next(entry for entry in _pool().entries if entry["name"] == "formation")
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
                "fighters": [{"pos": [0, 90000, -10000], "vel": 250, "heading": 270}],
            })
            pool.save(path)
            loaded = TacticalPool.load(path)
            wall = next(entry for entry in loaded.entries if entry["name"] == "wall")
            self.assertEqual(len(four_fighters(wall)), 4)
            self.assertEqual(four_fighters(wall)[0]["pos"][1], 90000.0)

    def test_offline_frames_match_the_scenario(self):
        pool = _pool()
        crank = next(entry for entry in pool.entries if entry["name"] == "crank")
        frames = build_offline_episode(crank, length=2)
        observation = parse_step(frames[0])
        self.assertEqual(len(frames), 2)
        self.assertEqual(len(observation.allies), 3)
        self.assertEqual(len(observation.enemies), 4)
        self.assertGreaterEqual(observation.ownship.position[1], 0.0)
        self.assertEqual(len(frames[0]["friend_missiles"]), 1)
        break_turn = next(entry for entry in pool.entries if entry["name"] == "break")
        broken = build_offline_episode(break_turn, length=1)
        self.assertEqual(len(parse_step(broken[0]).enemy_missiles), 1)

    def test_opening_aggressiveness_holds_for_one_second(self):
        set_opening_aggressiveness({"aggressiveness": -0.7, "fighters": [{}]})
        self.assertAlmostEqual(opening_aggressiveness(0.0), -0.7)
        self.assertAlmostEqual(opening_aggressiveness(1.0), -0.7)
        self.assertIsNone(opening_aggressiveness(1.1))
        clear_opening_aggressiveness()
        self.assertIsNone(opening_aggressiveness(0.0))
