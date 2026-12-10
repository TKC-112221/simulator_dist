"""P1–P4 用のスクリプト command とフレーム変異。"""

from __future__ import annotations

import copy
import math

import numpy as np

from Agents.MyAgent.agent import CommandVector, NUM_WEAPONS


def aggressiveness_for_phase(phase: str, step: int = 0, rng=None) -> float:
    rng = rng or np.random.default_rng()
    if phase in ("p1_micro",):
        return 1.0
    if phase in ("p2_micro",):
        return 1.0
    if phase == "p3_micro":
        return float(rng.choice([-1.0, 1.0]))
    if phase == "p4_micro":
        # 対→一様→サイン波をステップで切替
        mode = (step // 8) % 3
        if mode == 0:
            return float(rng.choice([-1.0, 1.0]))
        if mode == 1:
            return float(rng.uniform(-1.0, 1.0))
        return float(math.sin(step / 5.0))
    return 1.0


def build_scripted_command(observation, phase: str = "p1_micro", step: int = 0, rng=None) -> CommandVector:
    """マクロを呼ばず外生 command を作る。"""
    rng = rng or np.random.default_rng()
    own = observation.ownship
    x = aggressiveness_for_phase(phase, step=step, rng=rng)
    if observation.enemies:
        target = observation.enemies[0]
        offset = np.asarray(target.position, dtype=np.float64) - own.position
        distance = float(np.linalg.norm(offset))
        direction = offset / max(distance, 1e-6)
        # 回避寄りなら横へずらす
        if x < 0.0:
            lateral = np.array([-direction[1], direction[0], 0.0], dtype=np.float64)
            if float(np.linalg.norm(lateral)) < 1e-6:
                lateral = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            lateral = lateral / max(float(np.linalg.norm(lateral)), 1e-6)
            direction = direction * 0.2 + lateral * 0.8
            direction = direction / max(float(np.linalg.norm(direction)), 1e-6)
        speed = 280.0 + 40.0 * max(x, 0.0)
        pose = np.concatenate([own.position + direction * speed * 8.0, direction * speed])
        enemy = np.zeros(8, dtype=np.float64)
        enemy[:3] = direction
        enemy[3] = min(distance / 1e5, 1.0)
        enemy[6] = 1.0
        permit = np.array([1.0 if x >= 0.0 and distance < 60000.0 else 0.0], dtype=np.float64)
    else:
        direction = np.asarray(observation.team_forward, dtype=np.float64)
        direction = direction / max(float(np.linalg.norm(direction)), 1e-6)
        speed = 300.0
        pose = np.concatenate([own.position + direction * speed * 8.0, direction * speed])
        enemy = np.zeros(8, dtype=np.float64)
        permit = np.zeros(NUM_WEAPONS, dtype=np.float64)
    # Phase 4 は target_pose あり／なしを交互に出す。原点座標と「命令なし」を分ける。
    has_pose = not (phase == "p4_micro" and (int(step) % 2 == 1))
    return CommandVector(pose, enemy, float(x), permit, has_target_pose=has_pose)


def mutate_frames_for_phase(frames: list[dict], phase: str, rng=None) -> list[dict]:
    """オフライン収集向けに標的配置を少し変える。"""
    rng = rng or np.random.default_rng()
    out = []
    for index, frame in enumerate(frames):
        item = copy.deepcopy(frame)
        enemies = item.get("enemies") or []
        if phase == "p2_micro" and enemies:
            mode = index % 4
            enemy = enemies[0]
            if mode == 1:
                # 複数標的
                twin = copy.deepcopy(enemy)
                twin["id"] = "bandit-b"
                twin["position"] = [
                    float(enemy["position"][0]) + 5000.0,
                    float(enemy["position"][1]),
                    float(enemy["position"][2]),
                ]
                enemies.append(twin)
            elif mode == 2:
                # ずらし
                enemy["position"][0] = float(enemy["position"][0]) + float(rng.uniform(-3000, 3000))
            elif mode == 3:
                # 回避標的（横移動）
                enemy["velocity"] = [250.0, 0.0, 0.0]
            item["enemies"] = enemies
        if phase == "p4_micro" and enemies:
            enemy = enemies[0]
            enemy["position"][1] = float(enemy["position"][1]) + float(rng.uniform(-10000, 10000))
        out.append(item)
    return out
