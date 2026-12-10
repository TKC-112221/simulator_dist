"""戦術シナリオ。

ドクトリンごとに、初期配置の箱・攻撃性・VGE 用の姿勢バイアスを持つ。
ルールで飛んだ側の軌跡が戦術の見本、相手側の軌跡がその対処になる。
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field

import numpy as np

from Agents.MyAgent.doctrines import DOCTRINES, get_doctrine


_HOLD_S = 25.0
_GLOBAL: float | None = None
_BY_TEAM: dict[str, float] = {}


def uses_tactical_init(phase: str) -> bool:
    """ミクロ追従の位相では配置を固定し、それ以外は戦術配置を使う。"""
    return str(phase or "") not in {"p1_micro", "p2_micro", "p3_micro", "p4_micro"}


def set_opening_aggressiveness(scenario: dict | None, team: str | None = None) -> None:
    """開始直後の攻撃性。team を付けるとその陣営だけに効く。"""
    global _GLOBAL
    if not scenario:
        if team:
            _BY_TEAM.pop(str(team), None)
        else:
            clear_opening_aggressiveness()
        return
    try:
        value = float(scenario.get("aggressiveness"))
    except (TypeError, ValueError):
        return
    if team:
        _BY_TEAM[str(team)] = value
        return
    _GLOBAL = value


def clear_opening_aggressiveness() -> None:
    global _GLOBAL
    _GLOBAL = None
    _BY_TEAM.clear()


def opening_aggressiveness(time: float, team: str | None = None) -> float | None:
    if float(time) > _HOLD_S:
        return None
    if team and str(team) in _BY_TEAM:
        return _BY_TEAM[str(team)]
    return _GLOBAL


def spawn_group(formation: str) -> dict:
    """戦闘機 4 機の初期箱。symmetric なので相手陣営にも同じ形が鏡写しで付く。"""
    half_x, half_y, z_mid, half_z = {
        "wall": (12000.0, 2000.0, -10000.0, 400.0),
        "spread": (20000.0, 2000.0, -10000.0, 600.0),
        "pincer": (24000.0, 3000.0, -10000.0, 800.0),
        "trail": (2000.0, 10000.0, -10000.0, 400.0),
        "column": (1500.0, 10000.0, -10000.0, 400.0),
        "echelon": (12000.0, 7000.0, -10000.0, 500.0),
        "high_low": (8000.0, 3000.0, -10000.0, 3000.0),
        "low": (10000.0, 3000.0, -5500.0, 800.0),
        "high": (10000.0, 3000.0, -14000.0, 600.0),
    }.get(formation, (12000.0, 4000.0, -10000.0, 1500.0))
    y_mid = 100000.0
    return {
        "number": 4,
        "type": "normal",
        "asset_slots": ["Fighter1", "Fighter2", "Fighter3", "Fighter4"],
        "symmetric": True,
        "lower": {
            "pos": [-half_x, y_mid - half_y, z_mid - half_z],
            "vel": 260.0,
            "heading": 240.0,
        },
        "upper": {
            "pos": [half_x, y_mid + half_y, z_mid + half_z],
            "vel": 280.0,
            "heading": 300.0,
        },
    }


def scenario_for_doctrine(name: str) -> dict:
    item = get_doctrine(name) or DOCTRINES[0]
    spacing = float(item.spacing_m)
    return {
        "name": item.name,
        "formation": item.formation,
        "tactic": item.tactic,
        "aggressiveness": float(item.aggression),
        "description": item.description,
        "pose_bias": [
            spacing / 2.5,
            float(item.trail_m) / 2.5,
            -float(item.altitude_split_m) / 2.5,
            float(item.flank_deg),
            0.0,
            0.0,
        ],
        "fighters": [spawn_group(item.formation)],
    }


def default_scenarios() -> list[dict]:
    """戦術初期化の抽選元。非対称な局面を数十持つ。"""
    from Agents.MyAgent.training.tactical_situations import tactical_situations

    return tactical_situations()


def apply_tactical_scenario(match: dict, scenario: dict | list | None) -> bool:
    """戦闘機の初期箱を差し替え、護衛機の箱は末尾に残す。配置が無ければ何もしない。"""
    if isinstance(scenario, list):
        groups = list(scenario)
    else:
        groups = fighter_groups(scenario)
    if not groups:
        return False
    states = match.get("initial_states")
    escorted = [
        item for item in states
        if isinstance(item, dict) and item.get("type") == "escorted"
    ] if isinstance(states, list) else []
    match["initial_states"] = list(groups) + escorted
    return True


def fighter_groups(scenario: dict | None) -> list:
    if not isinstance(scenario, dict):
        return []
    fighters = scenario.get("fighters")
    if isinstance(fighters, list):
        return list(fighters)
    return []


def element_frames(team: str, sign: float, length: int = 3, own_id: str = "wing-3") -> list[dict]:
    """編隊の端の機から見た短い観測列。sign が正なら +y 方向、負なら相手陣営の向き。"""
    frames = []
    allies = []
    for index, lateral in enumerate((-9000.0, -3000.0, 3000.0)):
        allies.append({
            "id": f"ally-{index}",
            "position": [lateral, 0.0, -10000.0],
            "velocity": [0.0, 280.0 * sign, 0.0],
            "alive": True,
        })
    for step in range(max(int(length), 1)):
        frames.append({
            "time": float(step),
            "dt": 1.0,
            "team_forward": [0.0, float(sign), 0.0],
            "ownship": {
                "id": own_id,
                "team": team,
                "position": [9000.0, 280.0 * sign * step, -10000.0],
                "velocity": [0.0, 280.0 * sign, 0.0],
                "forward": [0.0, float(sign), 0.0],
                "altitude": 10000.0,
                "remaining_missiles": 4,
                "initial_missiles": 4,
                "launchable": True,
                "flying_missiles": 0,
                "fuel_remaining": 2000.0,
                "alive": True,
            },
            "allies": allies,
            "enemies": [{
                "id": "bandit",
                "position": [0.0, 80000.0 * sign, -10000.0],
                "velocity": [0.0, -250.0 * sign, 0.0],
                "alive": True,
            }],
        })
    return frames


def build_offline_episode(scenario: dict | None, length: int = 3) -> list[dict]:
    """オフライン収集用。局面の名目配置があればその幾何、無ければドクトリンの編隊端。"""
    if isinstance(scenario, dict) and scenario.get("nominal"):
        from Agents.MyAgent.training.tactical_situations import frames_from_situation

        frames = frames_from_situation(scenario, length=length)
        if frames:
            return frames
    name = str((scenario or {}).get("name") or "wall_commit")
    item = get_doctrine(name)
    sign = -1.0 if item is not None and item.formation in {"high", "low"} else 1.0
    team = "Blue" if sign < 0.0 else "Red"
    return element_frames(team, sign, length=length)


@dataclass
class TacticalPool:
    """戦術初期化プール。JSON で追加可能。"""

    entries: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls, path: str) -> "TacticalPool":
        if not os.path.isfile(path):
            return cls(default_scenarios())
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        entries = list(payload.get("entries", []))
        return cls(entries or default_scenarios())

    @classmethod
    def ensure(cls, path: str) -> "TacticalPool":
        current = default_scenarios()
        names = {str(item.get("name")) for item in current}
        if os.path.isfile(path):
            pool = cls.load(path)
            have = {str(item.get("name")) for item in pool.entries}
            if names <= have:
                return pool
        pool = cls(current)
        pool.save(path)
        return pool

    def sample(self, rng=None) -> dict:
        rng = rng or np.random.default_rng()
        if not self.entries:
            return copy.deepcopy(scenario_for_doctrine(DOCTRINES[0].name))
        return copy.deepcopy(self.entries[int(rng.integers(0, len(self.entries)))])

    def add(self, entry: dict) -> None:
        self.entries.append(dict(entry))

    def save(self, path: str) -> None:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"entries": self.entries}, handle, ensure_ascii=False, indent=2)


_SNAPSHOTS: list[dict] = []


def remember_tactical_snapshot(snapshot: dict) -> None:
    """学習に効いた初期状態を、戦術初期化プールへ戻すための記録。"""
    if not snapshot:
        return
    _SNAPSHOTS.append(dict(snapshot))
    if len(_SNAPSHOTS) > 256:
        del _SNAPSHOTS[: len(_SNAPSHOTS) - 256]


def tactical_snapshot_pool() -> tuple[dict, ...]:
    return tuple(_SNAPSHOTS)
