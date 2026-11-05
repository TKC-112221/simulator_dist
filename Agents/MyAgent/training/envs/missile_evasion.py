"""P3 ミサイル回避シナリオ用フレームと command。"""

from __future__ import annotations

import copy

import numpy as np

from Agents.MyAgent.agent import CommandVector, NUM_WEAPONS
from Agents.MyAgent.architecture.test_dataflow import calm_frame, inbound_missile_frame


def evasion_command(observation) -> CommandVector:
    """x=-1。脅威から離れる横方向 pose。"""
    own = observation.ownship
    if observation.enemy_missiles:
        missile = observation.enemy_missiles[0]
        inbound = np.asarray(missile.position, dtype=np.float64) - own.position
        inbound = inbound / max(float(np.linalg.norm(inbound)), 1e-6)
        lateral = np.array([-inbound[1], inbound[0], 0.0], dtype=np.float64)
        if float(np.linalg.norm(lateral)) < 1e-6:
            lateral = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        direction = lateral / max(float(np.linalg.norm(lateral)), 1e-6)
    else:
        direction = np.asarray(observation.team_forward, dtype=np.float64)
        direction = direction / max(float(np.linalg.norm(direction)), 1e-6)
    speed = 320.0
    pose = np.concatenate([own.position + direction * speed * 10.0, direction * speed])
    enemy = np.zeros(8, dtype=np.float64)
    return CommandVector(pose, enemy, -1.0, np.zeros(NUM_WEAPONS, dtype=np.float64))


def build_evasion_frames(length: int = 6, seed: int = 0) -> list[dict]:
    """着弾猶予を残した接近ミサイル列。"""
    rng = np.random.default_rng(seed)
    frames = []
    for t in range(length):
        frame = inbound_missile_frame(time=float(t))
        # 距離を少し伸ばして 2 秒以上の猶予を作る
        missile = frame["enemy_missiles"][0]
        missile["position"][0] = 12000.0 + 500.0 * float(rng.uniform(-1, 1)) - 700.0 * t
        missile["velocity"] = [-650.0, float(rng.uniform(-20, 20)), 0.0]
        frames.append(frame)
    return frames


def mix_p3_episode(attack_frames: list[dict], evade: bool, seed: int = 0) -> list[dict]:
    if evade:
        return build_evasion_frames(length=max(len(attack_frames), 4), seed=seed)
    return [copy.deepcopy(frame) for frame in attack_frames]
