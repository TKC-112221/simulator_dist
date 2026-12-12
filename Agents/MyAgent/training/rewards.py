"""ミクロ報酬とミサイル無力化判定。学習ループ専用。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from Agents.MyAgent.agent import clip, kinematic_range_m, norm, specific_energy


@dataclass(frozen=True)
class MicroRewardWeights:
    obedience: float = 1.0
    energy: float = 0.01
    kill: float = 0.2
    death: float = 1.0
    delay: float = 0.01
    designated: float = 0.15
    neutralize_time: float = 0.05
    n_min: float = 0.5
    n_max: float = 2.0
    hit_threshold: float = 0.5
    evasion_n: float = 1.0


@dataclass(frozen=True)
class MicroRewardInputs:
    distance_m: float
    heading_error_rad: float
    speed_error_mps: float
    specific_energy: float
    aggressiveness: float
    killed: bool = False
    died: bool = False
    designated_hit: bool = False
    launch_delay_s: float = 0.0
    neutralized: int = 0
    elapsed_steps: int = 0
    hit_rate: float = 0.0
    n_t: float | None = None


@dataclass(frozen=True)
class MissileDefeatInput:
    missile_position: np.ndarray
    missile_velocity: np.ndarray
    own_position: np.ndarray
    own_velocity: np.ndarray
    own_altitude: float
    missile_altitude: float
    glide_ratio: float = 6.0
    burn_time_s: float = 12.0
    gimbal_deg: float = 60.0
    lethal_radius_m: float = 30.0
    previous_range_rate: float | None = None
    los_rate_rad_s: float = 0.0


def action_follow_errors(desired_direction, desired_speed, reference_velocity) -> tuple[float, float]:
    """復号した操作と、命令速度ベクトルの差。戻り値は方位誤差(rad)と速度誤差(m/s)。"""
    desired = np.asarray(desired_direction, dtype=np.float64).reshape(-1)
    desired_norm = float(np.linalg.norm(desired))
    desired = desired / desired_norm if desired_norm > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    reference = np.asarray(reference_velocity, dtype=np.float64).reshape(-1)
    commanded = float(np.linalg.norm(reference))
    if commanded < 1e-6:
        heading = 0.0
    else:
        heading = float(np.arccos(np.clip(np.dot(desired, reference / commanded), -1.0, 1.0)))
    return heading, abs(float(desired_speed) - commanded)


def follow_match_reward(heading_rad: float, speed_error_mps: float) -> float:
    """大きな速度誤差でも傾きが残る追従点。120m/s の外れを 30m/s スケールで潰さない。"""
    alignment = math.exp(-abs(float(heading_rad)))
    speed = max(0.0, 1.0 - abs(float(speed_error_mps)) / 150.0)
    return alignment + speed


def obedience_reward(distance_m: float, heading_error_rad: float, speed_error_mps: float) -> float:
    distance = max(float(distance_m), 0.0)
    proximity = math.exp(-distance / 5000.0)
    pose = math.exp(-distance / 8000.0)
    alignment = math.exp(-abs(float(heading_error_rad)))
    speed = math.exp(-abs(float(speed_error_mps)) / 30.0)
    return pose + proximity * (alignment + speed)


def energy_reward(value: float) -> float:
    return math.log(max(float(value), 1.0))


def kill_reward(aggressiveness: float, weight: float = 1.0) -> float:
    return float(weight) * float(aggressiveness)


def death_penalty(aggressiveness: float, n_t: float, scale: float = 1.0) -> float:
    return -float(scale) * math.exp(-float(n_t) * (float(aggressiveness) + 1.0))


def scheduled_sharpness(hit_rate: float, threshold: float, n_min: float, n_max: float) -> float:
    span = 1.0 - float(threshold)
    if span <= 1e-6:
        fraction = 1.0 if hit_rate >= 1.0 else 0.0
    else:
        fraction = clip((float(hit_rate) - float(threshold)) / span, 0.0, 1.0)
    return float(n_min) + (float(n_max) - float(n_min)) * fraction


def on_target_obedience() -> float:
    return obedience_reward(0.0, 0.0, 0.0)


def missile_defeat_flags(item: MissileDefeatInput) -> dict[str, bool | float]:
    offset = np.asarray(item.own_position, dtype=np.float64) - np.asarray(item.missile_position, dtype=np.float64)
    distance = norm(offset)
    missile_speed = norm(item.missile_velocity)
    own_speed = norm(item.own_velocity)
    hit = distance <= item.lethal_radius_m
    speed_defeated = missile_speed < own_speed * 1.1
    energy = max(0.0, specific_energy(item.missile_position, item.missile_velocity))
    reachable = kinematic_range_m(energy, missile_speed, item.own_altitude, item.glide_ratio, item.burn_time_s)
    range_defeated = distance > item.lethal_radius_m and reachable < distance
    gimbal_defeated = False
    if distance > 1e-6 and missile_speed > 1.0:
        line_of_sight = offset / distance
        pointing = clip(float(np.dot(item.missile_velocity / missile_speed, line_of_sight)), -1.0, 1.0)
        angle = math.degrees(math.acos(pointing))
        gimbal_defeated = angle > item.gimbal_deg
    range_rate = 0.0 if distance <= 1e-6 else float(np.dot(offset, item.own_velocity - item.missile_velocity) / distance)
    diverging = (
        item.previous_range_rate is not None
        and item.previous_range_rate <= 0.0
        and range_rate > 0.0
        and distance > item.lethal_radius_m
    )
    ground = item.missile_altitude <= 0.0
    # 距離が未知の MWS でも、視線角速度が大きいときは命中コースを外している。
    los_sliding = abs(float(item.los_rate_rad_s)) > 0.15
    return {
        "hit": hit,
        "kinematic_speed": speed_defeated,
        "kinematic_range": range_defeated,
        "gimbal": gimbal_defeated,
        "diverging": diverging,
        "ground": ground,
        "los_sliding": los_sliding,
        "range_rate": range_rate,
    }


def missile_neutralized(flags: dict) -> bool:
    if flags["hit"]:
        return False
    return any(
        flags[name]
        for name in ("kinematic_speed", "kinematic_range", "gimbal", "diverging", "ground", "los_sliding")
    )


def micro_reward(phase: int, inputs: MicroRewardInputs, weights: MicroRewardWeights | None = None) -> dict[str, float]:
    weights = weights or MicroRewardWeights()
    phase = max(int(phase), 1)
    obedience = weights.obedience * obedience_reward(
        inputs.distance_m, inputs.heading_error_rad, inputs.speed_error_mps
    )
    energy = weights.energy * energy_reward(inputs.specific_energy)
    kill = kill_reward(inputs.aggressiveness, weights.kill) if inputs.killed else 0.0
    designated = weights.designated if inputs.designated_hit else 0.0
    delay = weights.delay * max(float(inputs.launch_delay_s), 0.0)
    sharpness = inputs.n_t
    if sharpness is None:
        sharpness = weights.evasion_n if phase == 3 else scheduled_sharpness(
            inputs.hit_rate, weights.hit_threshold, weights.n_min, weights.n_max
        )
    death = death_penalty(inputs.aggressiveness, sharpness, weights.death) if inputs.died else 0.0
    neutralize = float(inputs.neutralized) - weights.neutralize_time * max(int(inputs.elapsed_steps), 0)
    terms = {
        "obedience": 0.0,
        "energy": 0.0,
        "kill": 0.0,
        "death": 0.0,
        "delay": 0.0,
        "designated": 0.0,
        "neutralize": 0.0,
    }
    if phase == 1:
        terms["obedience"] = obedience
        terms["energy"] = energy
    elif phase == 2 or (phase == 3 and inputs.aggressiveness >= 0.0):
        terms["obedience"] = obedience
        terms["energy"] = energy
        terms["designated"] = designated
        terms["delay"] = -delay
    elif phase == 3:
        terms["obedience"] = obedience
        terms["energy"] = energy
        terms["neutralize"] = neutralize
        terms["death"] = death
    else:
        terms["obedience"] = obedience
        terms["energy"] = energy
        terms["kill"] = kill
        terms["death"] = death
        terms["designated"] = designated
        terms["delay"] = -delay
    terms["total"] = float(sum(terms.values()))
    terms["n_t"] = float(sharpness)
    return terms


def detection_step_reward(seen_enemy_ids, truth_enemy_ids, ally_detected=()) -> float:
    """捕捉できていない敵は減点、探知されていない味方は加点。"""
    seen = {str(item) for item in seen_enemy_ids}
    truth = {str(item) for item in truth_enemy_ids}
    missed = len(truth - seen)
    stealth = sum(1 for flag in ally_detected if not flag)
    return float(-0.05 * missed + 0.05 * stealth)
