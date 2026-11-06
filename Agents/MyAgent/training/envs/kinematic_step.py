"""ミクロ学習用の 1 秒積分。行動が次の位置とミサイル無力化に効く。"""

from __future__ import annotations

import copy

import numpy as np

from Agents.MyAgent.agent import specific_energy
from Agents.MyAgent.training.rewards import MissileDefeatInput, missile_neutralized, missile_defeat_flags


def step_kinematics(frame: dict, action, dt: float = 1.0) -> tuple[dict, dict]:
    """自機は指令速度で 1 秒進む。誘導弾は等速。命中と無力化を返す。"""
    nxt = copy.deepcopy(frame)
    own = nxt.get("ownship") or {}
    direction = np.asarray(getattr(action, "desired_direction", [1.0, 0.0, 0.0]), dtype=np.float64)
    speed = float(getattr(action, "desired_speed", 250.0))
    if float(np.linalg.norm(direction)) < 1e-8:
        direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    direction = direction / max(float(np.linalg.norm(direction)), 1e-6)
    velocity = direction * speed
    position = np.asarray(own.get("position", [0.0, 0.0, -10000.0]), dtype=np.float64) + velocity * dt
    own["position"] = position.tolist()
    own["velocity"] = velocity.tolist()
    own["forward"] = direction.tolist()
    own["altitude"] = float(-position[2])
    own["alive"] = True
    nxt["ownship"] = own
    nxt["time"] = float(frame.get("time", 0.0)) + dt

    friends = list(nxt.get("friend_missiles") or [])
    if getattr(action, "launch", False) and int(own.get("remaining_missiles", 0)) > 0:
        own["remaining_missiles"] = int(own["remaining_missiles"]) - 1
        friends.append({
            "id": f"shot-{len(friends)}-{int(nxt['time'])}",
            "position": position.tolist(),
            "velocity": (direction * 800.0).tolist(),
            "alive": True,
        })

    moved_friends = []
    for missile in friends:
        missile_position = np.asarray(missile.get("position", position), dtype=np.float64)
        missile_velocity = np.asarray(missile.get("velocity", direction * 800.0), dtype=np.float64)
        missile["position"] = (missile_position + missile_velocity * dt).tolist()
        missile["velocity"] = missile_velocity.tolist()
        moved_friends.append(missile)
    friends = moved_friends

    killed = False
    enemies = []
    for enemy in list(nxt.get("enemies") or []):
        enemy_position = np.asarray(enemy.get("position", [0.0, 0.0, 0.0]), dtype=np.float64)
        enemy_velocity = np.asarray(enemy.get("velocity", [0.0, 0.0, 0.0]), dtype=np.float64)
        enemy_position = enemy_position + enemy_velocity * dt
        kept_friends = []
        hit = False
        for missile in friends:
            missile_position = np.asarray(missile["position"], dtype=np.float64)
            if float(np.linalg.norm(missile_position - enemy_position)) <= 30.0:
                hit = True
                killed = True
                continue
            kept_friends.append(missile)
        friends = kept_friends
        if hit:
            continue
        enemy["position"] = enemy_position.tolist()
        enemies.append(enemy)
    nxt["enemies"] = enemies
    nxt["friend_missiles"] = friends

    neutralized = 0
    survived = []
    died = False
    own_velocity = velocity
    for missile in list(nxt.get("enemy_missiles") or []):
        missile_position = np.asarray(missile.get("position", position), dtype=np.float64)
        missile_velocity = np.asarray(missile.get("velocity", [0.0, 0.0, 0.0]), dtype=np.float64)
        missile_position = missile_position + missile_velocity * dt
        missile["position"] = missile_position.tolist()
        distance = float(np.linalg.norm(position - missile_position))
        if distance <= 30.0:
            died = True
            own["alive"] = False
            continue
        altitude = float(-missile_position[2])
        flags = missile_defeat_flags(MissileDefeatInput(
            missile_position=missile_position,
            missile_velocity=missile_velocity,
            own_position=position,
            own_velocity=own_velocity,
            own_altitude=float(own.get("altitude", 10000.0)),
            missile_altitude=altitude,
            previous_range_rate=missile.get("_range_rate"),
        ))
        missile["_range_rate"] = float(flags["range_rate"])
        if missile_neutralized(flags):
            neutralized += 1
            continue
        survived.append(missile)
    nxt["enemy_missiles"] = survived
    info = {
        "died": died,
        "killed": killed,
        "neutralized": neutralized,
        "specific_energy": float(specific_energy(position, velocity, altitude=float(own.get("altitude", 0.0)))),
    }
    return nxt, info
