"""提出用エージェント。実行に必要な判断ロジックはこのファイルにまとめてある。

1機に1エージェント。戦闘中の判断は HierarchicalRuleAgent が行い、
Policy の action は使わない。テストは architecture/ に残してある。
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch
from gymnasium import spaces
from torch import nn

try:
    from ASRCAISim1.core import (
        MotionState,
        SingleAssetAgent,
        Track2D,
        Track3D,
        getValueFromJsonKRD,
    )
except (ImportError, FileNotFoundError):
    MotionState = None
    Track2D = None
    Track3D = None
    getValueFromJsonKRD = None

    class SingleAssetAgent:
        """シミュレータ本体が無い環境でも、このモジュールを読み込めるようにする台。"""

        def initialize(self):
            return None

        def validate(self):
            return None

        def serializeInternalState(self, archive, full):
            return None




# --- types.py ---

"""階層型空戦エージェントの入出力契約。

座標系は NED（x 北、y 東、z 下）を前提にする。位置・速度の単位は m と m/s。
学習済みモデルへ差し替えるときも、ここにある形と値域を守る。
"""


from dataclasses import dataclass, field

import numpy as np

# パディング後の固定長。論理側のリストはこの長さで打ち切らない。
MAX_HISTORY = 8
MAX_ENEMY_AIRCRAFT = 8
MAX_ALLY_AIRCRAFT = 8
MAX_ENEMY_ESCORTS = 4
MAX_ENEMY_MISSILES = 16
MAX_FRIEND_MISSILES = 16

# 1 機種のミサイルだけを持つ現行シナリオ向け。武器が増えたらこの定数を広げる。
NUM_WEAPONS = 1
WEAPON_STATE_DIM = 4
# [残弾レシオ, 発射可能, 飛翔中の本数/同時射撃上限, 残弾があるか]

COMM_DIM = 8
COMM_COVER = 0
COMM_SALVO = 1
COMM_TARGET_SLOT = 2
COMM_AGGRESSIVENESS = 3
COMM_DIR_X = 4
COMM_DIR_Y = 5
COMM_DIR_Z = 6
COMM_CONFIDENCE = 7

TARGET_ENEMY_DIM = 8
# [方向 xyz, 正規化距離, スロット, 残弾レシオ, 生存, 予備]

POSE_DIM = 6  # 目標位置 xyz + 目標速度 xyz
# マクロ出力の中で射撃許可ロジットが始まる位置。連続値の tanh とは別扱い。
MACRO_PERMIT_INDEX = POSE_DIM + TARGET_ENEMY_DIM + 1
# fromDirAndVel が実際に読むミクロ出力。pitch / yaw / roll / desired_speed は使わない。
MICRO_FLIGHT_INDICES = (3, 4, 5, 6)  # accel, desired_direction xyz
MICRO_LAUNCH_INDEX = 8
# 発射は稀なので、BCE では非発射側に引っ張られないよう正例を重くする。
FIRE_POS_WEIGHT = 8.0
INITIAL_ENEMY_MISSILES = 4

# Specific Energy をこの値で割って feedback の energy_state にする。
ENERGY_SCALE = 20000.0
G = 9.80665


def as_vec(value, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,):
        raise ValueError(f"{name} の形状は {(size,)} である必要があります（実際は {array.shape}）")
    return array


@dataclass(eq=False)
class KinematicState:
    """機体または誘導弾の運動状態。"""

    entity_id: str
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))
    alive: bool = True

    def __post_init__(self) -> None:
        self.entity_id = str(self.entity_id)
        self.position = as_vec(self.position, 3, f"{self.entity_id}.position")
        self.velocity = as_vec(self.velocity, 3, f"{self.entity_id}.velocity")
        self.acceleration = as_vec(self.acceleration, 3, f"{self.entity_id}.acceleration")
        self.alive = bool(self.alive)


@dataclass(eq=False)
class MissileObservation:
    """敵誘導弾。MWS は方位だけなので、距離未知のときは推定位置を入れる。"""

    entity_id: str
    position: np.ndarray
    velocity: np.ndarray
    observer_position: np.ndarray
    direction: np.ndarray
    direction_rate: np.ndarray
    range_known: bool
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))
    alive: bool = True

    def __post_init__(self) -> None:
        self.entity_id = str(self.entity_id)
        self.position = as_vec(self.position, 3, f"{self.entity_id}.position")
        self.velocity = as_vec(self.velocity, 3, f"{self.entity_id}.velocity")
        self.observer_position = as_vec(self.observer_position, 3, f"{self.entity_id}.observer_position")
        self.direction = as_vec(self.direction, 3, f"{self.entity_id}.direction")
        self.direction_rate = as_vec(self.direction_rate, 3, f"{self.entity_id}.direction_rate")
        self.acceleration = as_vec(self.acceleration, 3, f"{self.entity_id}.acceleration")
        self.range_known = bool(self.range_known)
        self.alive = bool(self.alive)


@dataclass(eq=False)
class OwnshipState:
    entity_id: str
    team: str
    position: np.ndarray
    velocity: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    down: np.ndarray
    altitude: float
    remaining_missiles: int
    initial_missiles: int
    launchable: bool
    flying_missiles: int
    fuel_remaining: float
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    alive: bool = True

    def __post_init__(self) -> None:
        self.entity_id = str(self.entity_id)
        self.team = str(self.team)
        self.position = as_vec(self.position, 3, "ownship.position")
        self.velocity = as_vec(self.velocity, 3, "ownship.velocity")
        self.acceleration = as_vec(self.acceleration, 3, "ownship.acceleration")
        self.forward = as_vec(self.forward, 3, "ownship.forward")
        self.right = as_vec(self.right, 3, "ownship.right")
        self.down = as_vec(self.down, 3, "ownship.down")
        self.angular_velocity = as_vec(self.angular_velocity, 3, "ownship.angular_velocity")
        self.altitude = float(self.altitude)
        self.remaining_missiles = int(self.remaining_missiles)
        self.initial_missiles = int(self.initial_missiles)
        self.launchable = bool(self.launchable)
        self.flying_missiles = int(self.flying_missiles)
        self.fuel_remaining = float(self.fuel_remaining)
        self.alive = bool(self.alive)

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))


@dataclass(eq=False)
class StepObservation:
    """1Hz の 1 ステップ分の観測。"""

    time: float
    dt: float
    ownship: OwnshipState
    team_forward: np.ndarray
    allies: tuple[KinematicState, ...] = ()
    enemies: tuple[KinematicState, ...] = ()
    enemy_escorts: tuple[KinematicState, ...] = ()
    enemy_missiles: tuple[MissileObservation, ...] = ()
    friend_missiles: tuple[KinematicState, ...] = ()
    d_line: float | None = None
    d_out: float | None = None

    def __post_init__(self) -> None:
        self.time = float(self.time)
        self.dt = float(self.dt)
        self.team_forward = as_vec(self.team_forward, 3, "team_forward")
        self.allies = tuple(self.allies)
        self.enemies = tuple(self.enemies)
        self.enemy_escorts = tuple(self.enemy_escorts)
        self.enemy_missiles = tuple(self.enemy_missiles)
        self.friend_missiles = tuple(self.friend_missiles)
        if self.d_line is not None:
            self.d_line = float(self.d_line)
        if self.d_out is not None:
            self.d_out = float(self.d_out)


@dataclass(eq=False)
class ObservationHistory:
    """古い順に並んだ観測。最低 1 ステップ。"""

    steps: tuple[StepObservation, ...]

    def __post_init__(self) -> None:
        self.steps = tuple(self.steps)
        if len(self.steps) == 0:
            raise ValueError("観測履歴は 1 ステップ以上必要です")

    @property
    def latest(self) -> StepObservation:
        return self.steps[-1]


@dataclass(eq=False)
class WeaponCountOutput:
    """現在見えている敵の残弾と、これまでに見た敵陣営全体の残弾。"""

    enemy_ids: tuple[str, ...]
    remaining: np.ndarray
    ratio: np.ndarray
    team_remaining: int
    team_ratio: float
    ledger_ids: tuple[str, ...]
    ledger_remaining: np.ndarray

    def __post_init__(self) -> None:
        self.enemy_ids = tuple(str(item) for item in self.enemy_ids)
        self.remaining = np.asarray(self.remaining, dtype=np.float64)
        self.ratio = np.asarray(self.ratio, dtype=np.float64)
        self.team_remaining = int(self.team_remaining)
        self.team_ratio = float(self.team_ratio)
        self.ledger_ids = tuple(str(item) for item in self.ledger_ids)
        self.ledger_remaining = np.asarray(self.ledger_remaining, dtype=np.float64)

    def as_arrays(self) -> dict[str, np.ndarray]:
        ratio = np.zeros(MAX_ENEMY_AIRCRAFT, dtype=np.float64)
        remaining = np.zeros(MAX_ENEMY_AIRCRAFT, dtype=np.float64)
        mask = np.zeros(MAX_ENEMY_AIRCRAFT, dtype=np.float64)
        count = min(len(self.ratio), MAX_ENEMY_AIRCRAFT)
        ratio[:count] = self.ratio[:count]
        remaining[:count] = self.remaining[:count]
        mask[:count] = 1.0
        return {
            "ratio": ratio,
            "remaining": remaining,
            "mask": mask,
            "team_remaining": np.array([self.team_remaining], dtype=np.float64),
            "team_ratio": np.array([self.team_ratio], dtype=np.float64),
        }


@dataclass(eq=False)
class PredictedEntity:
    entity_id: str
    kind: str
    position: np.ndarray
    velocity: np.ndarray
    confidence: float
    energy: float

    def __post_init__(self) -> None:
        self.entity_id = str(self.entity_id)
        self.kind = str(self.kind)
        self.position = as_vec(self.position, 3, f"predicted.{self.entity_id}.position")
        self.velocity = as_vec(self.velocity, 3, f"predicted.{self.entity_id}.velocity")
        self.confidence = float(self.confidence)
        self.energy = float(self.energy)


@dataclass(eq=False)
class StatePrediction:
    horizon_s: float
    entities: tuple[PredictedEntity, ...]
    enemy_energy_total: float
    enemy_missile_energy_total: float
    mean_confidence: float

    def __post_init__(self) -> None:
        self.horizon_s = float(self.horizon_s)
        self.entities = tuple(self.entities)
        self.enemy_energy_total = float(self.enemy_energy_total)
        self.enemy_missile_energy_total = float(self.enemy_missile_energy_total)
        self.mean_confidence = float(self.mean_confidence)

    def of_kind(self, kind: str) -> tuple[PredictedEntity, ...]:
        return tuple(entity for entity in self.entities if entity.kind == kind)

    def as_arrays(self) -> dict[str, np.ndarray]:
        """kind ごとのパディング済み位置・速度・確信度。"""
        packed = {}
        for kind, limit in (
            ("ownship", 1),
            ("ally", MAX_ALLY_AIRCRAFT),
            ("enemy", MAX_ENEMY_AIRCRAFT),
            ("enemy_missile", MAX_ENEMY_MISSILES),
            ("friend_missile", MAX_FRIEND_MISSILES),
        ):
            rows = self.of_kind(kind)
            position = np.zeros((limit, 3), dtype=np.float64)
            velocity = np.zeros((limit, 3), dtype=np.float64)
            confidence = np.zeros(limit, dtype=np.float64)
            energy = np.zeros(limit, dtype=np.float64)
            mask = np.zeros(limit, dtype=np.float64)
            count = min(len(rows), limit)
            for index in range(count):
                position[index] = rows[index].position
                velocity[index] = rows[index].velocity
                confidence[index] = rows[index].confidence
                energy[index] = rows[index].energy
                mask[index] = 1.0
            packed[f"{kind}_position"] = position
            packed[f"{kind}_velocity"] = velocity
            packed[f"{kind}_confidence"] = confidence
            packed[f"{kind}_energy"] = energy
            packed[f"{kind}_mask"] = mask
        packed["enemy_energy_total"] = np.array([self.enemy_energy_total], dtype=np.float64)
        packed["enemy_missile_energy_total"] = np.array([self.enemy_missile_energy_total], dtype=np.float64)
        packed["mean_confidence"] = np.array([self.mean_confidence], dtype=np.float64)
        return packed


@dataclass(eq=False)
class ThreatOutput:
    threat_index: float
    per_missile: tuple[tuple[str, float], ...]
    missile_energy: float

    def __post_init__(self) -> None:
        self.threat_index = float(self.threat_index)
        self.per_missile = tuple((str(entity_id), float(value)) for entity_id, value in self.per_missile)
        self.missile_energy = float(self.missile_energy)

    def as_arrays(self) -> dict[str, np.ndarray]:
        values = np.zeros(MAX_ENEMY_MISSILES, dtype=np.float64)
        mask = np.zeros(MAX_ENEMY_MISSILES, dtype=np.float64)
        count = min(len(self.per_missile), MAX_ENEMY_MISSILES)
        for index in range(count):
            values[index] = self.per_missile[index][1]
            mask[index] = 1.0
        return {
            "threat_index": np.array([self.threat_index], dtype=np.float64),
            "per_missile": values,
            "per_missile_mask": mask,
            "missile_energy": np.array([self.missile_energy], dtype=np.float64),
        }


@dataclass(eq=False)
class DangerOutput:
    danger_index: float
    aggressiveness_scalar: float

    def __post_init__(self) -> None:
        self.danger_index = float(self.danger_index)
        self.aggressiveness_scalar = float(self.aggressiveness_scalar)

    def as_arrays(self) -> dict[str, np.ndarray]:
        return {
            "danger_index": np.array([self.danger_index], dtype=np.float64),
            "aggressiveness_scalar": np.array([self.aggressiveness_scalar], dtype=np.float64),
        }


@dataclass(eq=False)
class FeedbackVector:
    """ミクロからマクロへ戻す状態。danger_index は危険度モデルの値。"""

    danger_index: float
    weapon_state: np.ndarray
    energy_state: float

    def __post_init__(self) -> None:
        self.danger_index = float(self.danger_index)
        self.weapon_state = as_vec(self.weapon_state, WEAPON_STATE_DIM, "feedback.weapon_state")
        self.energy_state = float(self.energy_state)

    @staticmethod
    def zeros() -> "FeedbackVector":
        return FeedbackVector(0.0, np.zeros(WEAPON_STATE_DIM), 0.0)

    def as_arrays(self) -> dict[str, np.ndarray]:
        return {
            "danger_index": np.array([self.danger_index], dtype=np.float64),
            "weapon_state": self.weapon_state.copy(),
            "energy_state": np.array([self.energy_state], dtype=np.float64),
        }


@dataclass(eq=False)
class CommandVector:
    """マクロからミクロへの命令。ミクロは戦術を足さずこれに従う。"""

    target_pose: np.ndarray
    target_enemy: np.ndarray
    aggressiveness_scalar: float
    weapon_permit: np.ndarray
    has_target_pose: bool = True

    def __post_init__(self) -> None:
        self.target_pose = as_vec(self.target_pose, POSE_DIM, "command.target_pose")
        self.target_enemy = as_vec(self.target_enemy, TARGET_ENEMY_DIM, "command.target_enemy")
        self.aggressiveness_scalar = float(self.aggressiveness_scalar)
        self.weapon_permit = as_vec(self.weapon_permit, NUM_WEAPONS, "command.weapon_permit")
        self.has_target_pose = bool(self.has_target_pose)

    def as_arrays(self) -> dict[str, np.ndarray]:
        return {
            "target_pose": self.target_pose.copy(),
            "target_enemy": self.target_enemy.copy(),
            "aggressiveness_scalar": np.array([self.aggressiveness_scalar], dtype=np.float64),
            "weapon_permit": self.weapon_permit.copy(),
            "has_target_pose": np.array([1.0 if self.has_target_pose else 0.0], dtype=np.float64),
        }


@dataclass(eq=False)
class CommunicationVector:
    """味方マクロ同士の通信。段階 1 では離散プロトコルを連続値の決まったチャンネルに載せる。"""

    source_id: str
    values: np.ndarray

    def __post_init__(self) -> None:
        self.source_id = str(self.source_id)
        self.values = as_vec(self.values, COMM_DIM, "communication.values")

    def as_arrays(self) -> dict[str, np.ndarray]:
        return {"values": self.values.copy()}


@dataclass(eq=False)
class MacroOutput:
    communication: CommunicationVector
    command: CommandVector


@dataclass(eq=False)
class MicroAction:
    """1Hz の操縦出力。

    pitch / yaw / roll / accel は [-1, 1]。
    desired_direction と desired_speed は同じ追従則を、初期ルールベースと同じ
    目標方位・目標速度の指令としても表したもの。
    """

    pitch: float
    yaw: float
    roll: float
    accel: float
    launch: bool
    target_id: str
    desired_direction: np.ndarray
    desired_speed: float

    def __post_init__(self) -> None:
        self.pitch = float(self.pitch)
        self.yaw = float(self.yaw)
        self.roll = float(self.roll)
        self.accel = float(self.accel)
        self.launch = bool(self.launch)
        self.target_id = str(self.target_id)
        self.desired_direction = as_vec(self.desired_direction, 3, "micro.desired_direction")
        self.desired_speed = float(self.desired_speed)

    def as_arrays(self) -> dict[str, np.ndarray]:
        return {
            "attitude_accel": np.array([self.pitch, self.yaw, self.roll, self.accel], dtype=np.float64),
            "launch": np.array([1.0 if self.launch else 0.0], dtype=np.float64),
            "desired_direction": self.desired_direction.copy(),
            "desired_speed": np.array([self.desired_speed], dtype=np.float64),
        }


# --- kinematics.py ---

"""ルールベースモデルが共有する運動学。学習モデルはこの式に依存しない。"""


import numpy as np



def norm(vector: np.ndarray) -> float:
    return float(np.linalg.norm(vector))


def unit(vector: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    length = norm(vector)
    if length < 1e-8:
        if fallback is None:
            return np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return unit(fallback, np.array([1.0, 0.0, 0.0]))
    return np.asarray(vector, dtype=np.float64) / length


def clip(value: float, low: float, high: float) -> float:
    return float(min(high, max(low, value)))


def specific_energy(position: np.ndarray, velocity: np.ndarray, altitude: float | None = None) -> float:
    """E_s = h + v^2 / (2g)。高度は NED のとき -z。"""
    height = float(altitude) if altitude is not None else float(-position[2])
    speed_sq = float(np.dot(velocity, velocity))
    return height + speed_sq / (2.0 * G)


def body_axes(forward_hint: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """速度方向などから FSD（前・右・下）の直交基底を作る。"""
    forward = unit(forward_hint)
    world_down = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(world_down, forward)
    if norm(right) < 1e-6:
        right = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = unit(right)
    down = unit(np.cross(forward, right))
    return forward, right, down


def direction_with_pitch(horizontal: np.ndarray, pitch_deg: float) -> np.ndarray:
    """水平方位にピッチ角を足す。上向きを正、NED なので上昇は z が負。"""
    pitch = float(np.deg2rad(pitch_deg))
    flat = unit(np.array([horizontal[0], horizontal[1], 0.0], dtype=np.float64), horizontal)
    cosine = float(np.cos(pitch))
    return np.array([flat[0] * cosine, flat[1] * cosine, -float(np.sin(pitch))], dtype=np.float64)


def limit_heading_rate(direction: np.ndarray, velocity: np.ndarray, max_deg: float) -> np.ndarray:
    """現在の進行方向から、1 ステップで回せる方位変化を max_deg までに制限する。"""
    desired_h = np.array([direction[0], direction[1], 0.0], dtype=np.float64)
    current_h = np.array([velocity[0], velocity[1], 0.0], dtype=np.float64)
    if norm(desired_h) < 1e-6 or norm(current_h) < 1.0:
        return unit(direction)
    desired_h = unit(desired_h)
    current_h = unit(current_h)
    cross_z = float(current_h[0] * desired_h[1] - current_h[1] * desired_h[0])
    alignment = clip(float(np.dot(current_h, desired_h)), -1.0, 1.0)
    angle = float(np.arctan2(cross_z, alignment))
    limit = float(np.deg2rad(max_deg))
    angle = clip(angle, -limit, limit)
    cosine = float(np.cos(angle))
    sine = float(np.sin(angle))
    rotated = np.array(
        [
            cosine * current_h[0] - sine * current_h[1],
            sine * current_h[0] + cosine * current_h[1],
            0.0,
        ],
        dtype=np.float64,
    )
    horizontal_speed = max(float(np.hypot(direction[0], direction[1])), 1e-6)
    pitch = float(np.arctan2(-direction[2], horizontal_speed))
    cosine_pitch = float(np.cos(pitch))
    return np.array(
        [rotated[0] * cosine_pitch, rotated[1] * cosine_pitch, -float(np.sin(pitch))],
        dtype=np.float64,
    )


def rotate_horizontal(direction: np.ndarray, angle_rad: float) -> np.ndarray:
    """水平成分だけを z 軸まわりに回す。"""
    horizontal = np.array(direction, dtype=np.float64, copy=True)
    horizontal[2] = 0.0
    cosine = float(np.cos(angle_rad))
    sine = float(np.sin(angle_rad))
    rotated = np.array(
        [
            cosine * horizontal[0] - sine * horizontal[1],
            sine * horizontal[0] + cosine * horizontal[1],
            0.0,
        ],
        dtype=np.float64,
    )
    return unit(rotated, direction)


def normalized_engagement_range(
    own_position: np.ndarray,
    target_position: np.ndarray,
    r_head: float,
    r_tail: float,
) -> float:
    """初期ルールベースの射程正規化。RTail を 0、RHead を 1 とする。"""
    distance = norm(target_position - own_position)
    span = max(r_head - r_tail, 1.0)
    return (distance - r_tail) / span


def kinematic_range_m(
    specific_energy_value: float,
    missile_speed: float,
    own_altitude: float,
    glide_ratio: float,
    burn_time: float,
) -> float:
    """比エネルギーで滑空できる距離に、燃焼中の直進距離を足した到達距離。"""
    glide = max(0.0, specific_energy_value - own_altitude) * glide_ratio
    return glide + max(missile_speed, 0.0) * burn_time


def missile_threat(
    own_position: np.ndarray,
    own_velocity: np.ndarray,
    own_altitude: float,
    missile_position: np.ndarray,
    missile_velocity: np.ndarray,
    confidence: float,
    glide_ratio: float,
    burn_time: float,
    gimbal_rad: float,
    lethal_radius: float,
    los_rate: float = 0.0,
) -> tuple[float, float]:
    """現在の速度を保ったとき、誘導弾が自機へ届く運動学的な脅威。

    戻り値は (threat, specific_energy)。比例航法で追えるかは、
    シーカー角・接近速度・比エネルギーの滑空距離で近似する。
    """
    energy = max(0.0, specific_energy(missile_position, missile_velocity))
    offset = own_position - missile_position
    distance = norm(offset)
    if distance < lethal_radius:
        return 1.0, energy
    line_of_sight = offset / distance
    missile_speed = norm(missile_velocity)
    own_speed = norm(own_velocity)
    if missile_speed < 1.0:
        return 0.0, energy

    pointing = float(np.dot(missile_velocity / missile_speed, line_of_sight))
    pointing = clip(pointing, -1.0, 1.0)
    angle = float(np.arccos(pointing))
    relative_velocity = own_velocity - missile_velocity
    closing_speed = float(-np.dot(relative_velocity, line_of_sight))

    kinematic_range = kinematic_range_m(
        energy, missile_speed, own_altitude, glide_ratio, burn_time
    )
    reach = 1.0 if kinematic_range >= distance else kinematic_range / distance
    gimbal_factor = 1.0 if angle <= gimbal_rad else 0.1
    if closing_speed <= 0.0:
        closing_factor = 0.1
    else:
        closing_factor = clip(closing_speed / missile_speed, 0.0, 1.0)
    # 計画書の運動学的無力化: 誘導弾が自機より十分速くないときは脅威を下げる。
    speed_factor = 0.15 if missile_speed < own_speed * 1.1 and distance > lethal_radius else 1.0
    belief = 0.4 + 0.6 * clip(confidence, 0.0, 1.0)
    # 比例航法: LOS レートが 0 に近いほど命中コース。大きいほど回避が効いている。
    # レートが測れていない（0）ときは既存の運動学脅威をそのまま使う。
    rate = abs(float(los_rate))
    los_factor = float(np.exp(-rate / 0.05)) if rate > 1e-4 else 1.0
    threat = clip(
        speed_factor * reach * gimbal_factor * closing_factor * max(pointing, 0.0) * belief * los_factor,
        0.0,
        1.0,
    )
    return threat, energy


# --- base.py ---

"""データフロー上の親クラス。

戦闘中の 1 ステップは次の順で進む。

1. EnemyWeaponCounter が観測履歴と前ステップの残弾から敵の残弾を更新する。
2. StatePredictor が 1 秒後の運動と確信度、敵側の比エネルギーを出す。
3. StaticThreatModel が、回避しない場合の被弾しやすさを出す。
4. DangerIndexModel が、離散化した agressiveness ごとの被弾期待を出す。
5. MacroAgent が通信ベクトルと command を出す。入力には前ステップの feedback を使う。
6. MicroAgent が command に従い、1Hz の操縦と発射可否を出す。
7. MicroAgent が次ステップ用の feedback を組み立てる。

CentralizedCritic は訓練時だけ使う。分散実行の戦闘ステップからは呼ばない。
学習実装へ替えるときは、同じメソッドシグネチャの具象クラスをパイプラインに渡す。
"""


from abc import ABC, abstractmethod

import numpy as np



class Component(ABC):
    """差し替え単位。ルールベース実装は学習しない。"""

    name = "component"

    def reset(self) -> None:
        """エピソード境界。隠れ状態を持つ実装だけが上書きする。"""
        return None


class EnemyWeaponCounter(Component):
    """敵陣営残弾数カウント。"""

    name = "enemy_weapon_counter"

    @abstractmethod
    def step(
        self,
        history: ObservationHistory,
        previous: WeaponCountOutput | None,
    ) -> WeaponCountOutput:
        """過去数ステップと前ステップの残弾出力から、現在の残弾レシオを返す。"""


class StatePredictor(Component):
    """1 秒先の状態予測。"""

    name = "state_predictor"

    @abstractmethod
    def predict(
        self,
        history: ObservationHistory,
        command: CommandVector | None = None,
    ) -> StatePrediction:
        """自機・味方・敵機・双方の誘導弾の予測位置・速度・確信度と、敵側エネルギーの合計。

        command を渡すと、自機だけはその命令を 1 秒実行した未来になる。
        """


class StaticThreatModel(Component):
    """回避を仮定しない衝突予測。"""

    name = "static_threat"

    @abstractmethod
    def evaluate(self, observation: StepObservation, prediction: StatePrediction) -> ThreatOutput:
        """今の軌道を維持したときの被弾しやすさ。0 は届かない、1 はほぼ当たる。"""


class DangerIndexModel(Component):
    """agressiveness を変えたときの被弾期待。マクロが回避の強さを選ぶために使う。"""

    name = "danger_index"

    def __init__(self, aggressiveness_grid: np.ndarray):
        grid = np.asarray(aggressiveness_grid, dtype=np.float64).reshape(-1)
        if grid.size == 0 or np.any(grid < -1.0) or np.any(grid > 1.0):
            raise ValueError("agressiveness のグリッドは [-1, 1] の空でない配列です")
        self.aggressiveness_grid = grid

    @abstractmethod
    def evaluate(
        self,
        observation: StepObservation,
        prediction: StatePrediction,
        threat: ThreatOutput,
        aggressiveness_scalar: float,
    ) -> DangerOutput:
        """指定した agressiveness で回避すると仮定した被弾確率。"""

    def evaluate_batch(
        self,
        observation: StepObservation,
        prediction: StatePrediction,
        threat: ThreatOutput,
        scalars: np.ndarray | None = None,
    ) -> tuple[DangerOutput, ...]:
        chosen = self.aggressiveness_grid if scalars is None else np.asarray(scalars, dtype=np.float64)
        return tuple(
            self.evaluate(observation, prediction, threat, float(value))
            for value in chosen
        )


class MacroAgent(Component):
    """機体ごとの戦術アクター。中央の管制は置かない。"""

    name = "macro"

    @abstractmethod
    def act(
        self,
        history: ObservationHistory,
        prediction: StatePrediction,
        threat: ThreatOutput,
        weapon_count: WeaponCountOutput,
        danger_batch: tuple[DangerOutput, ...],
        ally_comms: tuple[CommunicationVector, ...],
        feedback: FeedbackVector,
    ) -> MacroOutput:
        """味方への通信と、自機ミクロへの command。"""


class MicroAgent(Component):
    """フライ・バイ・ワイヤ。戦術判断はせず command に従う。"""

    name = "micro"

    @abstractmethod
    def act(
        self,
        observation: StepObservation,
        prediction: StatePrediction,
        danger: DangerOutput,
        command,
    ) -> MicroAction:
        """ピッチ・ヨー・ロール・加速度と、武器の発射。"""

    @abstractmethod
    def build_feedback(self, observation: StepObservation, danger: DangerOutput) -> FeedbackVector:
        """次のマクロステップへ返す feedback。"""


class CentralizedCritic(Component):
    """訓練時だけ存在する俯瞰評価。戦闘中の step では使わない。"""

    name = "centralized_critic"

    @abstractmethod
    def evaluate(
        self,
        histories: tuple[ObservationHistory, ...],
        predictions: tuple[StatePrediction, ...],
        threats: tuple[ThreatOutput, ...],
        weapon_counts: tuple[WeaponCountOutput, ...],
        truth: dict | None = None,
    ) -> float:
        """複数機の状態に対するスカラー価値。truth は訓練時の未探知情報。"""


# --- contracts.py ---

"""各コンポーネントの出力が契約の値域に入っているかを確認する。"""


import numpy as np



class ContractError(ValueError):
    """入出力の形または値域が契約と違う。"""


def _finite(name: str, value: np.ndarray) -> None:
    if not np.all(np.isfinite(value)):
        raise ContractError(f"{name} に有限でない値が含まれています")


def _in_range(name: str, value: np.ndarray, low: float, high: float) -> None:
    _finite(name, value)
    if np.any(value < low - 1e-6) or np.any(value > high + 1e-6):
        raise ContractError(f"{name} が [{low}, {high}] の外です: {value}")


def check_weapon_count(output: WeaponCountOutput, observation: StepObservation) -> None:
    expected = tuple(enemy.entity_id for enemy in observation.enemies)
    if output.enemy_ids != expected:
        raise ContractError(
            f"残弾カウントの敵 ID 順が観測と一致しません: {output.enemy_ids} != {expected}"
        )
    if output.remaining.shape != (len(expected),) or output.ratio.shape != (len(expected),):
        raise ContractError("残弾カウントの配列長が敵機数と一致しません")
    _finite("weapon.remaining", output.remaining)
    _in_range("weapon.ratio", output.ratio, 0.0, 1.0)
    if np.any(output.remaining < -1e-6):
        raise ContractError("残弾数が負です")
    if output.ledger_remaining.shape != (len(output.ledger_ids),):
        raise ContractError("残弾台帳の長さが ID 数と一致しません")
    _finite("weapon.ledger", output.ledger_remaining)
    _in_range("weapon.team_ratio", np.array([output.team_ratio]), 0.0, 1.0)
    if output.team_remaining < 0:
        raise ContractError("陣営残弾数が負です")
    ledger_sum = int(np.sum(output.ledger_remaining)) if len(output.ledger_ids) else 0
    if output.team_remaining != ledger_sum:
        raise ContractError("陣営残弾数が台帳合計と一致しません")


def check_prediction(output: StatePrediction) -> None:
    if output.horizon_s <= 0.0:
        raise ContractError("予測ホライズンは正の秒数である必要があります")
    _in_range("prediction.mean_confidence", np.array([output.mean_confidence]), 0.0, 1.0)
    if not np.isfinite(output.enemy_energy_total) or not np.isfinite(output.enemy_missile_energy_total):
        raise ContractError("予測エネルギーが有限でありません")
    kinds = {"ownship", "ally", "enemy", "enemy_missile", "friend_missile"}
    for entity in output.entities:
        if entity.kind not in kinds:
            raise ContractError(f"未知の予測種別です: {entity.kind}")
        _finite(f"prediction.{entity.entity_id}.position", entity.position)
        _finite(f"prediction.{entity.entity_id}.velocity", entity.velocity)
        _in_range(f"prediction.{entity.entity_id}.confidence", np.array([entity.confidence]), 0.0, 1.0)
        if not np.isfinite(entity.energy):
            raise ContractError(f"{entity.entity_id} の予測エネルギーが有限でありません")
    ownships = output.of_kind("ownship")
    if len(ownships) != 1:
        raise ContractError("状態予測には自機が 1 つだけ含まれる必要があります")


def check_threat(output: ThreatOutput) -> None:
    _in_range("threat_index", np.array([output.threat_index]), 0.0, 1.0)
    for entity_id, value in output.per_missile:
        _in_range(f"threat.{entity_id}", np.array([value]), 0.0, 1.0)
    if output.per_missile:
        highest = max(value for _, value in output.per_missile)
        if output.threat_index + 1e-6 < highest:
            raise ContractError("threat_index は弾ごとの脅威の最大値以上である必要があります")
    elif output.threat_index != 0.0:
        raise ContractError("誘導弾がないときの threat_index は 0 です")
    if not np.isfinite(output.missile_energy) or output.missile_energy < 0.0:
        raise ContractError("誘導弾エネルギーの合計が不正です")


def check_danger(output: DangerOutput) -> None:
    _in_range("danger_index", np.array([output.danger_index]), 0.0, 1.0)
    _in_range("danger.aggressiveness", np.array([output.aggressiveness_scalar]), -1.0, 1.0)


def check_feedback(output: FeedbackVector) -> None:
    _in_range("feedback.danger_index", np.array([output.danger_index]), 0.0, 1.0)
    _in_range("feedback.weapon_state", output.weapon_state, 0.0, 1.0)
    _in_range("feedback.energy_state", np.array([output.energy_state]), 0.0, 3.0)


def check_command(output) -> None:
    _finite("command.target_pose", output.target_pose)
    _finite("command.target_enemy", output.target_enemy)
    _in_range("command.aggressiveness", np.array([output.aggressiveness_scalar]), -1.0, 1.0)
    _in_range("command.weapon_permit", output.weapon_permit, 0.0, 1.0)
    if float(np.sum(output.weapon_permit)) > 1.0 + 1e-6:
        raise ContractError("weapon_permit は one-hot（同時に 1 武器まで）です")
    if output.weapon_permit.shape != (NUM_WEAPONS,):
        raise ContractError("weapon_permit の長さが武器数と一致しません")


def check_communication(output: CommunicationVector) -> None:
    if output.values.shape != (COMM_DIM,):
        raise ContractError("通信ベクトルの長さが契約と一致しません")
    _finite("communication", output.values)
    _in_range("communication.cover", output.values[COMM_COVER:COMM_COVER + 1], 0.0, 1.0)
    _in_range("communication.salvo", output.values[COMM_SALVO:COMM_SALVO + 1], 0.0, 1.0)
    _in_range("communication.slot", output.values[COMM_TARGET_SLOT:COMM_TARGET_SLOT + 1], 0.0, 1.0)
    _in_range(
        "communication.aggressiveness",
        output.values[COMM_AGGRESSIVENESS:COMM_AGGRESSIVENESS + 1],
        -1.0,
        1.0,
    )
    _in_range("communication.direction", output.values[4:7], -1.0, 1.0)
    _in_range("communication.confidence", output.values[COMM_CONFIDENCE:COMM_CONFIDENCE + 1], 0.0, 1.0)
    if not output.source_id:
        raise ContractError("通信ベクトルの送信元 ID が空です")


def check_macro(output: MacroOutput) -> None:
    check_communication(output.communication)
    check_command(output.command)


def check_micro(output: MicroAction) -> None:
    _in_range(
        "micro.attitude",
        np.array([output.pitch, output.yaw, output.roll, output.accel]),
        -1.0,
        1.0,
    )
    _finite("micro.desired_direction", output.desired_direction)
    norm = float(np.linalg.norm(output.desired_direction))
    if abs(norm - 1.0) > 1e-3:
        raise ContractError(f"desired_direction は単位ベクトルである必要があります（ノルム {norm}）")
    if not np.isfinite(output.desired_speed) or output.desired_speed <= 0.0:
        raise ContractError("desired_speed は正の有限値である必要があります")


def check_ally_comms(comms: tuple[CommunicationVector, ...] | list[CommunicationVector]) -> None:
    for comm in comms:
        check_communication(comm)


# --- comm_bus.py ---

"""同じプロセス内の味方マクロが通信ベクトルを受け渡すための置き場。

今ステップの送信は current に置き、read は前ステップの全員分だけを返す。
同じステップ内の実行順で、先に動いた機体だけが読まれる非対称は起きない。
"""




class TeamCommBus:
    def __init__(self) -> None:
        self._current: dict[tuple[str, str], CommunicationVector] = {}
        self._previous: dict[tuple[str, str], CommunicationVector] = {}
        self._time: float | None = None

    def reset(self) -> None:
        self._current.clear()
        self._previous.clear()
        self._time = None

    def begin_step(self, time: float) -> None:
        """時刻が進んだ最初の機体が、前ステップの送信を全員の受信バッファへ移す。"""
        time = float(time)
        if self._time is None:
            self._time = time
            return
        if time > self._time + 1e-6 or time + 0.5 < self._time:
            self._previous = self._current
            self._current = {}
            self._time = time

    def publish(self, team: str, message: CommunicationVector) -> None:
        self._current[(str(team), message.source_id)] = message

    def read(self, team: str, source_id: str) -> tuple[CommunicationVector, ...]:
        team = str(team)
        source_id = str(source_id)
        return tuple(
            message
            for (message_team, message_id), message in self._previous.items()
            if message_team == team and message_id != source_id
        )


COMM_BUS = TeamCommBus()


# --- observation.py ---

"""観測辞書をデータフローの型に変換する。シミュレータ型には依存しない。"""


import numpy as np



def _vec(value, default: np.ndarray | None = None) -> np.ndarray:
    if value is None:
        if default is None:
            return np.zeros(3, dtype=np.float64)
        return np.array(default, dtype=np.float64, copy=True)
    return np.asarray(value, dtype=np.float64).reshape(3)


def parse_step(payload: dict) -> StepObservation:
    """プレーンな dict から 1 ステップ観測を作る。

    敵誘導弾は range_known が偽のとき、観測点から direction 方向へ
    assumed_range だけ置いた推定位置を使う。速度は自機へ向かう assumed_speed。
    """
    own_payload = payload["ownship"]
    forward = own_payload.get("forward")
    if forward is None:
        forward, right, down = body_axes(_vec(own_payload.get("velocity"), np.array([1.0, 0.0, 0.0])))
    else:
        forward = unit(_vec(forward))
        right = own_payload.get("right")
        down = own_payload.get("down")
        if right is None or down is None:
            forward, right, down = body_axes(forward)
        else:
            right = unit(_vec(right))
            down = unit(_vec(down))
    position = _vec(own_payload["position"])
    altitude = own_payload.get("altitude")
    if altitude is None:
        altitude = float(-position[2])
    ownship = OwnshipState(
        entity_id=str(own_payload.get("id", "own")),
        team=str(own_payload.get("team", "")),
        position=position,
        velocity=_vec(own_payload.get("velocity")),
        acceleration=_vec(own_payload.get("acceleration")),
        forward=forward,
        right=right,
        down=down,
        angular_velocity=_vec(own_payload.get("angular_velocity")),
        altitude=float(altitude),
        remaining_missiles=int(own_payload.get("remaining_missiles", 0)),
        initial_missiles=int(own_payload.get("initial_missiles", 4)),
        launchable=bool(own_payload.get("launchable", False)),
        flying_missiles=int(own_payload.get("flying_missiles", 0)),
        fuel_remaining=float(own_payload.get("fuel_remaining", 0.0)),
        alive=bool(own_payload.get("alive", True)),
    )
    return StepObservation(
        time=float(payload.get("time", 0.0)),
        dt=float(payload.get("dt", 1.0)),
        ownship=ownship,
        team_forward=_vec(payload.get("team_forward"), np.array([0.0, 1.0, 0.0])),
        allies=tuple(_parse_kinematic(item) for item in payload.get("allies", ())),
        enemies=tuple(_parse_kinematic(item) for item in payload.get("enemies", ())),
        enemy_escorts=tuple(_parse_kinematic(item) for item in _escort_items(payload)),
        enemy_missiles=tuple(_parse_missile(item) for item in payload.get("enemy_missiles", ())),
        friend_missiles=tuple(_parse_kinematic(item) for item in payload.get("friend_missiles", ())),
        d_line=payload.get("d_line"),
        d_out=payload.get("d_out"),
    )


def _escort_items(payload: dict):
    """敵護衛機。明示リストが無ければ、enemies のうち escort が真のもの。"""
    listed = payload.get("enemy_escorts")
    if listed is not None:
        return listed
    return [item for item in payload.get("enemies", ()) if item.get("escort")]


def _parse_kinematic(item: dict) -> KinematicState:
    return KinematicState(
        entity_id=str(item.get("id", "")),
        position=_vec(item.get("position")),
        velocity=_vec(item.get("velocity")),
        acceleration=_vec(item.get("acceleration")),
        alive=bool(item.get("alive", True)),
    )


def _parse_missile(item: dict) -> MissileObservation:
    observer = _vec(item.get("observer_position"))
    direction = unit(_vec(item.get("direction"), np.array([1.0, 0.0, 0.0])))
    range_known = bool(item.get("range_known", False))
    if range_known:
        position = _vec(item.get("position"))
        velocity = _vec(item.get("velocity"))
    else:
        assumed_range = float(item.get("assumed_range", 20000.0))
        assumed_speed = float(item.get("assumed_speed", 800.0))
        position = observer + direction * assumed_range
        velocity = -direction * assumed_speed
    return MissileObservation(
        entity_id=str(item.get("id", "")),
        position=position,
        velocity=velocity,
        acceleration=_vec(item.get("acceleration")),
        observer_position=observer,
        direction=direction,
        direction_rate=_vec(item.get("direction_rate")),
        range_known=range_known,
        alive=bool(item.get("alive", True)),
    )


def json_get(node, key: str, default=None):
    """dict とシミュレータの nljson の両方から値を取り出す。"""
    if node is None:
        return default
    try:
        if isinstance(node, dict):
            if key not in node:
                return default
            value = node[key]
        else:
            if hasattr(node, "contains") and not node.contains(key):
                return default
            value = node[key]
    except Exception:
        return default
    if callable(value):
        try:
            return value()
        except Exception:
            return value
    return value


def json_items(node) -> list:
    if node is None:
        return []
    try:
        return list(node.items())
    except Exception:
        return []


def json_list(node, key: str) -> list:
    value = json_get(node, key, [])
    if value is None:
        return []
    try:
        return list(value)
    except TypeError:
        return []


def vector_or_none(value) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size < 3 or not np.all(np.isfinite(array[:3])):
        return None
    return array[:3].copy()


# --- rule_based.py ---

"""学習しない暫定実装。

射撃・離脱の閾値は初期ルールベース（BasicAACRuleBasedAgent01）の
kShoot、kBreak、同時射撃数、回避高度に合わせてある。
RHead / RTail そのものはシミュレータの getRmax が要るため、
同じ正規化（RTail=0, RHead=1）を定数の射程帯で代用する。
"""


from dataclasses import dataclass, replace

import numpy as np



@dataclass
class RuleBasedConfig:
    initial_enemy_missiles: int = INITIAL_ENEMY_MISSILES
    association_gate_m: float = 3000.0
    prediction_horizon_s: float = 1.0
    k_shoot: float = 0.25
    k_break: float = 0.2
    n_msl_simul: int = 1
    theta_evasion_deg: float = -45.0
    theta_normal_deg: float = 10.0
    theta_withdraw_deg: float = 15.0
    cmd_delta_az_deg: float = 45.0
    h_evasion: float = 4000.0
    h_normal: float = 12000.0
    minimum_v: float = 200.0
    nominal_speed: float = 300.0
    nominal_throttle: float = 1.0
    r_head_m: float = 50000.0
    r_tail_m: float = 15000.0
    threat_evade: float = 0.45
    glide_ratio: float = 6.0
    burn_time_s: float = 12.0
    gimbal_deg: float = 60.0
    lethal_radius_m: float = 30.0
    nose_align_deg: float = 25.0
    aggressiveness_grid: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)
    # 空なら従来の単一ルール。名前があるときだけ編隊・戦術・攻撃性を切り替える。
    doctrine: str = ""
    formation: str = ""
    tactic: str = ""
    approach_aggression: float = 0.75
    spacing_m: float = 0.0
    trail_m: float = 0.0
    altitude_split_m: float = 0.0
    flank_deg: float = 0.0
    crank_deg: float = 70.0
    crank_hold_s: float = 10.0
    split_targets: bool = False
    cold_wing: bool = False


def _match_series(history: ObservationHistory, kind: str, entity_id: str):
    found = []
    for step in history.steps:
        if kind == "ownship":
            if step.ownship.entity_id == entity_id:
                found.append((step.time, step.dt, step.ownship.position, step.ownship.velocity))
            continue
        bucket = {
            "ally": step.allies,
            "enemy": step.enemies,
            "enemy_missile": step.enemy_missiles,
            "friend_missile": step.friend_missiles,
        }[kind]
        for entity in bucket:
            if entity.entity_id == entity_id:
                found.append((step.time, step.dt, entity.position, entity.velocity))
                break
    return found


def _extrapolate(samples, horizon: float, acceleration_hint=None) -> tuple[np.ndarray, np.ndarray, float]:
    """等加速度で horizon 秒先を外挿する。差分が取れないときは観測加速度を使う。"""
    time, step_dt, position, velocity = samples[-1]
    hint = np.zeros(3, dtype=np.float64) if acceleration_hint is None else np.asarray(acceleration_hint, dtype=np.float64)
    if len(samples) >= 2:
        prev_time, _, _, prev_velocity = samples[-2]
        dt = time - prev_time
        # 時刻が取れないと差分が 0 になり、加速度が桁で暴れる。
        if dt < 1e-4:
            dt = step_dt if step_dt > 1e-4 else 1.0
        acceleration = (velocity - prev_velocity) / dt
        if float(np.linalg.norm(acceleration)) < 1e-3 and float(np.linalg.norm(hint)) > 1e-3:
            acceleration = hint
        confidence = min(1.0, 0.45 + 0.2 * (len(samples) - 1))
    else:
        acceleration = hint if float(np.linalg.norm(hint)) > 1e-3 else np.zeros(3, dtype=np.float64)
        confidence = 0.35
    next_velocity = velocity + acceleration * horizon
    next_position = position + velocity * horizon + 0.5 * acceleration * horizon * horizon
    return next_position, next_velocity, confidence


def _command_future(observation: StepObservation, command: CommandVector, horizon: float) -> tuple[np.ndarray, np.ndarray]:
    """候補 command を horizon 秒実行した自機の位置と速度。"""
    own = observation.ownship
    if not command.has_target_pose:
        acceleration = np.asarray(own.acceleration, dtype=np.float64)
        velocity = own.velocity + acceleration * horizon
        position = own.position + own.velocity * horizon + 0.5 * acceleration * horizon * horizon
        return position, velocity
    desired = np.asarray(command.target_pose[3:6], dtype=np.float64)
    if float(np.linalg.norm(desired)) < 1.0:
        offset = np.asarray(command.target_pose[:3], dtype=np.float64) - own.position
        desired = unit(offset, own.velocity) * max(own.speed, 1.0)
    return own.position + desired * horizon, desired


def _condition_prediction(
    prediction: StatePrediction,
    observation: StepObservation,
    command: CommandVector | None,
    horizon: float,
) -> StatePrediction:
    """自機の予測だけを、候補行動を取った 1 秒後へ置き換える。"""
    if command is None:
        return prediction
    position, velocity = _command_future(observation, command, horizon)
    altitude = float(-position[2]) + observation.ownship.altitude - float(-observation.ownship.position[2])
    energy = specific_energy(position, velocity, altitude=altitude)
    replaced = False
    entities = []
    for entity in prediction.entities:
        if entity.kind == "ownship" and entity.entity_id == observation.ownship.entity_id:
            entities.append(PredictedEntity(
                entity.entity_id, "ownship", position, velocity, entity.confidence, energy,
            ))
            replaced = True
        else:
            entities.append(entity)
    if not replaced:
        entities.insert(0, PredictedEntity(
            observation.ownship.entity_id, "ownship", position, velocity, 0.5, energy,
        ))
    return StatePrediction(
        horizon_s=prediction.horizon_s,
        entities=tuple(entities),
        enemy_energy_total=prediction.enemy_energy_total,
        enemy_missile_energy_total=prediction.enemy_missile_energy_total,
        mean_confidence=prediction.mean_confidence,
    )


class _MissileMemory:
    def __init__(self, entity_id: str, position: np.ndarray, velocity: np.ndarray, time: float):
        self.entity_id = entity_id
        self.position = position
        self.velocity = velocity
        self.time = time


class RuleBasedEnemyWeaponCounter(EnemyWeaponCounter):
    """truth ID の一致に加え、外挿位置がゲート内なら再検知とみなす。

    台帳と誘導弾メモリはエピソード中ずっと残す。履歴窓（最大 8 ステップ）から
    発射が押し出されても残弾は初期値に戻さない。呼び出し側が別の previous へ
    分岐したときだけ、渡された履歴を最初から再生する。
    """

    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()
        self.reset()

    def reset(self) -> None:
        super().reset()
        self._remaining: dict[str, int] = {}
        self._memories: list[_MissileMemory] = []
        self._last_time: float | None = None
        self._anchor: WeaponCountOutput | None = None

    def step(
        self,
        history: ObservationHistory,
        previous: WeaponCountOutput | None,
    ) -> WeaponCountOutput:
        latest_time = float(history.latest.time)
        continues = (
            previous is not None
            and previous is self._anchor
            and self._last_time is not None
            and latest_time > self._last_time + 1e-6
        )
        if continues:
            for step in history.steps:
                if float(step.time) > self._last_time + 1e-6:
                    self._ingest(step)
        else:
            self._remaining = {}
            self._memories = []
            for step in history.steps:
                self._ingest(step)
        self._last_time = latest_time
        output = self._pack(history.latest)
        self._anchor = output
        return output

    def _ingest(self, step: StepObservation) -> None:
        initial = self.config.initial_enemy_missiles
        for enemy in step.enemies:
            self._remaining.setdefault(enemy.entity_id, initial)
        for missile in step.enemy_missiles:
            if self._is_redetection(self._memories, missile, step.time):
                self._refresh(self._memories, missile, step.time)
                continue
            shooter = self._assign_shooter(missile, step, self._remaining)
            if shooter is not None and self._remaining.get(shooter, 0) > 0:
                self._remaining[shooter] -= 1
            self._memories.append(
                _MissileMemory(missile.entity_id, missile.position.copy(), missile.velocity.copy(), step.time)
            )

    def _pack(self, latest: StepObservation) -> WeaponCountOutput:
        initial = self.config.initial_enemy_missiles
        enemy_ids = tuple(enemy.entity_id for enemy in latest.enemies)
        counts = np.array(
            [self._remaining.get(entity_id, initial) for entity_id in enemy_ids],
            dtype=np.float64,
        )
        ratios = counts / float(initial) if initial > 0 else np.zeros_like(counts)
        ledger_ids = tuple(self._remaining.keys())
        ledger = np.array([self._remaining[entity_id] for entity_id in ledger_ids], dtype=np.float64)
        team_remaining = int(np.sum(ledger)) if ledger.size else 0
        capacity = max(len(ledger_ids) * initial, 1)
        team_ratio = 0.0 if not ledger_ids else team_remaining / capacity
        return WeaponCountOutput(
            enemy_ids=enemy_ids,
            remaining=counts,
            ratio=np.clip(ratios, 0.0, 1.0),
            team_remaining=team_remaining,
            team_ratio=float(np.clip(team_ratio, 0.0, 1.0)),
            ledger_ids=ledger_ids,
            ledger_remaining=ledger,
        )

    def _is_redetection(self, memories: list[_MissileMemory], missile: MissileObservation, time: float) -> bool:
        for memory in memories:
            if memory.entity_id == missile.entity_id:
                return True
            dt = max(0.0, time - memory.time)
            predicted = memory.position + memory.velocity * dt
            if norm(predicted - missile.position) <= self.config.association_gate_m:
                return True
        return False

    def _refresh(self, memories: list[_MissileMemory], missile: MissileObservation, time: float) -> None:
        for memory in memories:
            same_id = memory.entity_id == missile.entity_id
            dt = max(0.0, time - memory.time)
            predicted = memory.position + memory.velocity * dt
            close = norm(predicted - missile.position) <= self.config.association_gate_m
            if same_id or close:
                memory.position = missile.position.copy()
                memory.velocity = missile.velocity.copy()
                memory.time = time
                if same_id:
                    return

    def _assign_shooter(
        self,
        missile: MissileObservation,
        step: StepObservation,
        remaining: dict[str, int],
    ) -> str | None:
        best_id = None
        best_distance = float("inf")
        for enemy in step.enemies:
            if remaining.get(enemy.entity_id, 0) <= 0:
                continue
            if missile.range_known:
                distance = norm(enemy.position - missile.position)
            else:
                # 方位しか無いときは、自機に最も近い残弾のある敵を発射元とみなす。
                distance = norm(enemy.position - missile.observer_position)
            if distance < best_distance:
                best_distance = distance
                best_id = enemy.entity_id
        return best_id


class RuleBasedStatePredictor(StatePredictor):
    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()

    def predict(self, history: ObservationHistory, command: CommandVector | None = None) -> StatePrediction:
        horizon = self.config.prediction_horizon_s
        latest = history.latest
        entities: list[PredictedEntity] = []
        entities.append(self._predict_ownship(history, latest.ownship, horizon))
        for ally in latest.allies:
            entities.append(self._predict_track(history, "ally", ally, horizon, 1.0))
        for enemy in latest.enemies:
            entities.append(self._predict_track(history, "enemy", enemy, horizon, 1.0))
        for missile in latest.enemy_missiles:
            scale = 1.0 if missile.range_known else 0.45
            entities.append(self._predict_track(history, "enemy_missile", missile, horizon, scale))
        for missile in latest.friend_missiles:
            entities.append(self._predict_track(history, "friend_missile", missile, horizon, 1.0))
        enemy_energy = sum(entity.energy for entity in entities if entity.kind == "enemy")
        missile_energy = sum(entity.energy for entity in entities if entity.kind == "enemy_missile")
        mean_confidence = float(np.mean([entity.confidence for entity in entities])) if entities else 0.0
        prediction = StatePrediction(
            horizon_s=horizon,
            entities=tuple(entities),
            enemy_energy_total=float(enemy_energy),
            enemy_missile_energy_total=float(missile_energy),
            mean_confidence=mean_confidence,
        )
        return _condition_prediction(prediction, latest, command, horizon)

    def _predict_ownship(self, history: ObservationHistory, ownship: OwnshipState, horizon: float) -> PredictedEntity:
        samples = _match_series(history, "ownship", ownship.entity_id)
        position, velocity, confidence = _extrapolate(samples, horizon, ownship.acceleration)
        # 観測高度と -z の差（座標系のバイアス）を予測位置にも足す。
        altitude = float(-position[2]) + ownship.altitude - float(-ownship.position[2])
        energy = specific_energy(position, velocity, altitude=altitude)
        return PredictedEntity(ownship.entity_id, "ownship", position, velocity, confidence, energy)

    def _predict_track(
        self,
        history: ObservationHistory,
        kind: str,
        entity: KinematicState | MissileObservation,
        horizon: float,
        confidence_scale: float,
    ) -> PredictedEntity:
        samples = _match_series(history, kind, entity.entity_id)
        if not samples:
            samples = [(
                history.latest.time,
                history.latest.dt,
                np.asarray(entity.position, dtype=np.float64),
                np.asarray(entity.velocity, dtype=np.float64),
            )]
        position, velocity, confidence = _extrapolate(samples, horizon, getattr(entity, "acceleration", None))
        confidence = clip(confidence * confidence_scale, 0.0, 1.0)
        energy = max(0.0, specific_energy(position, velocity))
        return PredictedEntity(entity.entity_id, kind, position, velocity, confidence, energy)


class RuleBasedStaticThreatModel(StaticThreatModel):
    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()

    def evaluate(self, observation: StepObservation, prediction: StatePrediction) -> ThreatOutput:
        own = observation.ownship
        predicted = {entity.entity_id: entity for entity in prediction.of_kind("enemy_missile")}
        per_missile = []
        energy_total = 0.0
        gimbal = float(np.deg2rad(self.config.gimbal_deg))
        for missile in observation.enemy_missiles:
            future = predicted.get(missile.entity_id)
            if future is None:
                position = missile.position
                velocity = missile.velocity
                confidence = 0.35
                energy = max(0.0, specific_energy(position, velocity))
            else:
                # 確信度が低い予測には引っ張られないよう、現在状態へ戻す。
                weight = future.confidence
                position = weight * future.position + (1.0 - weight) * missile.position
                velocity = weight * future.velocity + (1.0 - weight) * missile.velocity
                confidence = future.confidence
                energy = max(0.0, future.energy)
            threat, _ = missile_threat(
                own.position,
                own.velocity,
                own.altitude,
                position,
                velocity,
                confidence,
                self.config.glide_ratio,
                self.config.burn_time_s,
                gimbal,
                self.config.lethal_radius_m,
                float(np.linalg.norm(missile.direction_rate)),
            )
            per_missile.append((missile.entity_id, threat))
            energy_total += energy
        threat_index = max((value for _, value in per_missile), default=0.0)
        return ThreatOutput(threat_index, tuple(per_missile), energy_total)


class RuleBasedDangerIndexModel(DangerIndexModel):
    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()
        super().__init__(np.asarray(self.config.aggressiveness_grid, dtype=np.float64))

    def evaluate(
        self,
        observation: StepObservation,
        prediction: StatePrediction,
        threat: ThreatOutput,
        aggressiveness_scalar: float,
    ) -> DangerOutput:
        aggressiveness = clip(aggressiveness_scalar, -1.0, 1.0)
        own_energy = max(0.0, specific_energy(observation.ownship.position, observation.ownship.velocity, observation.ownship.altitude))
        enemy_energy = max(0.0, prediction.enemy_energy_total)
        missile_energy = max(0.0, prediction.enemy_missile_energy_total)
        relative = own_energy / (own_energy + enemy_energy + missile_energy + 1.0)
        # x = -1 で回避を全開、x = 1 で回避しない、とみなす。
        evasion = (1.0 - aggressiveness) / 2.0
        confidence = clip(prediction.mean_confidence, 0.0, 1.0)
        mitigation = evasion * (0.35 + 0.55 * relative) * confidence
        # 確信度が低い脅威では危険度自体を縮め、不確実な予測への過剰反応を抑える。
        belief = 0.25 + 0.75 * confidence
        danger = clip(threat.threat_index * belief * (1.0 - mitigation), 0.0, 1.0)
        return DangerOutput(danger, aggressiveness)


class RuleBasedMacroAgent(MacroAgent):
    """初期ルールベースの ADVANCE / APPROACH / EVADE / WITHDRAW を command に写す。"""

    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()
        self.last_intent = "ADVANCE"
        self._crank_until = -1.0
        self._withdraw_until = -1.0
        self._prev_flying = 0
        self._prev_remaining = None

    def reset(self) -> None:
        super().reset()
        self.last_intent = "ADVANCE"
        self._crank_until = -1.0
        self._withdraw_until = -1.0
        self._prev_flying = 0
        self._prev_remaining = None

    def act(
        self,
        history: ObservationHistory,
        prediction: StatePrediction,
        threat: ThreatOutput,
        weapon_count: WeaponCountOutput,
        danger_batch: tuple[DangerOutput, ...],
        ally_comms: tuple[CommunicationVector, ...],
        feedback: FeedbackVector,
    ) -> MacroOutput:
        observation = history.latest
        own = observation.ownship
        self._update_shot_memory(observation)
        target, slot = self._select_target(observation, prediction, weapon_count, ally_comms)
        aggressiveness, intent = self._choose_aggressiveness(observation, threat, danger_batch, target)
        aggressiveness, intent = self._apply_feedback(aggressiveness, intent, feedback, threat)
        self.last_intent = intent
        direction, pose = self._command_pose(observation, prediction, target, intent)
        permit = self._weapon_permit(observation, target, intent)
        enemy_embedding = self._embed_target(own, target, slot, weapon_count)
        command = CommandVector(
            target_pose=pose,
            target_enemy=enemy_embedding,
            aggressiveness_scalar=aggressiveness,
            weapon_permit=permit,
        )
        communication = self._communicate(
            own, direction, aggressiveness, slot, len(observation.enemies),
            intent, prediction.mean_confidence, permit,
        )
        return MacroOutput(communication, command)

    def _update_shot_memory(self, observation: StepObservation) -> None:
        """自弾が増えた／残弾が減った直後にクランクタイマーを入れる（loft-shoot-and-crank）。"""
        own = observation.ownship
        remaining = int(own.remaining_missiles)
        flying = int(own.flying_missiles)
        prev_remaining = self._prev_remaining
        shot = False
        if prev_remaining is not None and remaining < prev_remaining:
            shot = True
        if flying > int(self._prev_flying):
            shot = True
        if shot:
            hold = max(float(self.config.crank_hold_s), 6.0)
            self._crank_until = max(float(self._crank_until), float(observation.time) + hold)
        self._prev_flying = flying
        self._prev_remaining = remaining

    def _apply_feedback(self, aggressiveness, intent, feedback, threat) -> tuple[float, str]:
        """前ステップのエネルギーと危険度で、攻めの強さだけを一段下げる。"""
        energy = float(feedback.energy_state)
        danger = float(feedback.danger_index)
        missiles_left = float(feedback.weapon_state[0]) if feedback.weapon_state.size else 1.0
        # 初回のゼロベクトルは未観測。ここで WITHDRAW にすると開始直後の教師が壊れる。
        if energy <= 0.0 and missiles_left <= 0.0 and danger <= 0.0:
            return aggressiveness, intent
        if missiles_left <= 0.0 and intent in ("APPROACH", "ADVANCE"):
            return min(aggressiveness, -0.2), "WITHDRAW"
        if energy < 0.35 and intent in ("APPROACH", "ADVANCE") and float(threat.threat_index) < 0.45:
            return min(aggressiveness, 0.15), "APPROACH"
        if danger > 0.7 and aggressiveness > 0.0 and float(threat.threat_index) > 0.2:
            lowered = "EVADE" if float(threat.threat_index) >= 0.45 else "WITHDRAW"
            return min(aggressiveness, 0.0), lowered
        return aggressiveness, intent

    def _choose_aggressiveness(self, observation, threat, danger_batch, target) -> tuple[float, str]:
        if self.config.doctrine:
            return self._doctrine_aggressiveness(observation, threat, target)
        breaking = False
        engagement = 1.0
        if target is not None:
            engagement = normalized_engagement_range(
                target.position, observation.ownship.position, self.config.r_head_m, self.config.r_tail_m
            )
            breaking = engagement <= self.config.k_break
        # 近距離・高脅威はハード回避。遠めのミサイルはノッチ／ビームで運動学的に無力化する。
        if threat.threat_index >= self.config.threat_evade or (breaking and threat.threat_index >= 0.2):
            if danger_batch:
                chosen = min(danger_batch, key=lambda item: (item.danger_index, -item.aggressiveness_scalar))
                return chosen.aggressiveness_scalar, "EVADE"
            return -1.0, "EVADE"
        if observation.enemy_missiles and threat.threat_index >= 0.22:
            if danger_batch:
                chosen = min(danger_batch, key=lambda item: (item.danger_index, -item.aggressiveness_scalar))
                return min(float(chosen.aggressiveness_scalar), -0.6), "NOTCH"
            return -0.85, "NOTCH"
        # 射撃直後は機首を外してシーカー／誘導を崩す（BVR loft-shoot-and-crank）。
        if float(observation.time) < float(self._crank_until) and threat.threat_index < self.config.threat_evade:
            return 0.05, "CRANK"
        if target is None:
            return 0.0, "ADVANCE"
        if breaking:
            return -0.5, "WITHDRAW"
        # 脅威があるときだけ危険度バッチで攻撃性を選ぶ。平穏な接近は従来どおり 0.75。
        if danger_batch and (threat.threat_index >= 0.15 or observation.enemy_missiles):
            approachable = [item for item in danger_batch if item.aggressiveness_scalar >= 0.0]
            pool = approachable or list(danger_batch)
            chosen = min(pool, key=lambda item: (item.danger_index, -item.aggressiveness_scalar))
            return float(np.clip(chosen.aggressiveness_scalar, 0.25, 1.0)), "APPROACH"
        return 0.75, "APPROACH"

    def _doctrine_aggressiveness(self, observation, threat, target) -> tuple[float, str]:
        from Agents.MyAgent.doctrines import classify_intent, slot_index

        own = observation.ownship
        ally_ids = [ally.entity_id for ally in observation.allies]
        slot, _count = slot_index(own.entity_id, ally_ids)
        engagement = 1.0
        breaking = False
        if target is not None:
            engagement = normalized_engagement_range(
                target.position, own.position, self.config.r_head_m, self.config.r_tail_m
            )
            breaking = engagement <= self.config.k_break
        aggression, intent, crank_until, withdraw_until = classify_intent(
            tactic=self.config.tactic,
            aggression=self.config.approach_aggression,
            threat=float(threat.threat_index),
            threat_evade=float(self.config.threat_evade),
            engagement=float(engagement),
            breaking=breaking,
            has_target=target is not None,
            has_missile=bool(observation.enemy_missiles),
            slot=slot,
            time=float(observation.time),
            crank_until=float(self._crank_until),
            withdraw_until=float(self._withdraw_until),
            k_shoot=float(self.config.k_shoot),
            crank_hold_s=float(self.config.crank_hold_s),
            cold_wing=bool(self.config.cold_wing),
        )
        self._crank_until = crank_until
        self._withdraw_until = withdraw_until
        return aggression, intent

    def _select_target(self, observation, prediction, weapon_count, ally_comms):
        if self.config.doctrine and self.config.split_targets:
            split = self._split_target(observation, prediction)
            if split is not None:
                return split
        enemies = list(observation.enemies)
        if not enemies:
            return None, 0
        supported = self._supported_slot(ally_comms, len(enemies))
        ratios = {entity_id: ratio for entity_id, ratio in zip(weapon_count.enemy_ids, weapon_count.ratio)}
        predicted = {entity.entity_id: entity for entity in prediction.of_kind("enemy")}

        def sort_key(index_enemy):
            index, enemy = index_enemy
            support_bias = 0 if index == supported else 1
            ratio = float(ratios.get(enemy.entity_id, 1.0))
            distance = norm(enemy.position - observation.ownship.position)
            return (support_bias, -ratio, distance)

        index, enemy = min(enumerate(enemies), key=sort_key)
        future = predicted.get(enemy.entity_id)
        if future is not None and future.confidence >= 0.5:
            aimed = KinematicState(enemy.entity_id, future.position, future.velocity, alive=enemy.alive)
            return aimed, index
        return enemy, index

    def _split_target(self, observation, prediction):
        """編隊スロットごとに別の敵を割り当てる。"""
        from Agents.MyAgent.doctrines import slot_index

        enemies = list(observation.enemies)
        if not enemies:
            return None
        own = observation.ownship
        slot, _count = slot_index(own.entity_id, [ally.entity_id for ally in observation.allies])
        ordered = sorted(enumerate(enemies), key=lambda item: norm(item[1].position - own.position))
        index, enemy = ordered[slot % len(ordered)]
        predicted = {entity.entity_id: entity for entity in prediction.of_kind("enemy")}
        future = predicted.get(enemy.entity_id)
        if future is not None and future.confidence >= 0.5:
            aimed = KinematicState(enemy.entity_id, future.position, future.velocity, alive=enemy.alive)
            return aimed, index
        return enemy, index

    def _supported_slot(self, ally_comms, enemy_count: int) -> int | None:
        for comm in ally_comms:
            if comm.values[COMM_COVER] > 0.5 or comm.values[COMM_SALVO] > 0.5:
                if enemy_count <= 1:
                    return 0
                slot = int(round(float(comm.values[COMM_TARGET_SLOT]) * (enemy_count - 1)))
                return int(np.clip(slot, 0, enemy_count - 1))
        return None

    def _command_pose(self, observation, prediction, target, intent):
        if self.config.doctrine:
            return self._doctrine_pose(observation, prediction, target, intent)
        own = observation.ownship
        speed = max(self.config.nominal_speed, self.config.minimum_v)
        # 初期ルールベースと同じく、未探知の前進は陣営の前方、離脱だけが後方。
        # ピッチは thetaNormal（通常 ±10°）に収め、垂直上昇を指令しない。
        if intent == "EVADE":
            horizontal = self._evade_direction(observation, prediction)
            pitch_deg = clip(
                (self.config.h_evasion - own.altitude) / 500.0,
                self.config.theta_evasion_deg,
                self.config.theta_normal_deg,
            )
        elif intent in ("NOTCH", "BEAM", "CRANK"):
            reference = observation.team_forward
            if target is not None:
                reference = target.position - own.position
            elif observation.enemy_missiles:
                nearest = min(
                    observation.enemy_missiles,
                    key=lambda missile: norm(missile.position - own.position),
                )
                reference = nearest.position - own.position
            angle = 90.0 if intent == "NOTCH" else float(self.config.crank_deg or 70.0)
            if intent == "BEAM":
                angle = max(angle, 80.0)
            sign = 1.0 if int(abs(hash(own.entity_id))) % 2 == 0 else -1.0
            horizontal = rotate_horizontal(reference, float(np.deg2rad(sign * angle)))
            pitch_deg = clip(
                (self.config.h_evasion - own.altitude) / 800.0,
                -abs(self.config.theta_normal_deg),
                abs(self.config.theta_normal_deg),
            )
        elif intent == "WITHDRAW":
            horizontal = -unit(observation.team_forward)
            pitch_deg = clip(
                (self.config.h_evasion - own.altitude) / 800.0,
                -abs(self.config.theta_withdraw_deg),
                abs(self.config.theta_withdraw_deg),
            )
        elif target is None:
            horizontal = unit(observation.team_forward)
            pitch_deg = clip(
                (self.config.h_normal - own.altitude) / 800.0,
                -abs(self.config.theta_normal_deg),
                abs(self.config.theta_normal_deg),
            )
        else:
            offset = target.position - own.position
            offset[2] = 0.0
            horizontal = unit(offset, observation.team_forward)
            distance = norm(target.position - own.position)
            altitude_command = self.config.h_normal if distance > 40000.0 else float(-target.position[2])
            # 射程手前では少しロフトしてから撃つ（BVR loft-shoot）。
            engagement = normalized_engagement_range(
                target.position, own.position, self.config.r_head_m, self.config.r_tail_m
            )
            if engagement <= self.config.k_shoot * 1.35:
                altitude_command = max(altitude_command, own.altitude + 800.0)
            pitch_deg = clip(
                (altitude_command - own.altitude) / 800.0,
                -abs(self.config.theta_normal_deg),
                abs(self.config.theta_normal_deg),
            )
        horizontal = self._keep_inside(observation, horizontal)
        direction = direction_with_pitch(horizontal, pitch_deg)
        pose_velocity = direction * speed
        pose_position = own.position + pose_velocity * 8.0
        pose = np.concatenate([pose_position, pose_velocity])
        return direction, pose

    def _doctrine_pose(self, observation, prediction, target, intent):
        from Agents.MyAgent.doctrines import aim_direction, altitude_command, slot_index

        own = observation.ownship
        speed = max(self.config.nominal_speed, self.config.minimum_v)
        ally_ids = [ally.entity_id for ally in observation.allies]
        slot, _count = slot_index(own.entity_id, ally_ids)
        target_position = None if target is None else target.position
        horizontal = aim_direction(
            own.position,
            observation.team_forward,
            [ally.position for ally in observation.allies],
            own.entity_id,
            ally_ids,
            target_position,
            intent,
            formation=self.config.formation,
            tactic=self.config.tactic,
            spacing_m=self.config.spacing_m,
            trail_m=self.config.trail_m,
            flank_deg=self.config.flank_deg,
            crank_deg=self.config.crank_deg,
        )
        if horizontal is None:
            horizontal = self._evade_direction(observation, prediction)
        if intent == "EVADE":
            pitch_limit_low = self.config.theta_evasion_deg
            pitch_limit_high = self.config.theta_normal_deg
            altitude_target = self.config.h_evasion
        elif intent == "WITHDRAW":
            pitch_limit_low = -abs(self.config.theta_withdraw_deg)
            pitch_limit_high = abs(self.config.theta_withdraw_deg)
            altitude_target = self.config.h_evasion
        else:
            pitch_limit_low = -abs(self.config.theta_normal_deg)
            pitch_limit_high = abs(self.config.theta_normal_deg)
            altitude_target = altitude_command(
                slot, self.config.formation, self.config.h_normal, self.config.altitude_split_m
            )
        horizontal = self._keep_inside(observation, horizontal)
        pitch_deg = clip((altitude_target - own.altitude) / 800.0, pitch_limit_low, pitch_limit_high)
        direction = direction_with_pitch(horizontal, pitch_deg)
        pose_velocity = direction * speed
        pose_position = own.position + pose_velocity * 8.0
        return direction, np.concatenate([pose_position, pose_velocity])

    def _evade_direction(self, observation: StepObservation, prediction: StatePrediction) -> np.ndarray:
        own = observation.ownship
        locations = {missile.entity_id: missile.position for missile in observation.enemy_missiles}
        for entity in prediction.of_kind("enemy_missile"):
            if entity.confidence >= 0.4:
                locations[entity.entity_id] = entity.position
        away = np.zeros(3, dtype=np.float64)
        if observation.enemy_missiles:
            # 最も近い誘導弾から離れる。初期ルールベースは MWS 方位の逆へ回頭する。
            nearest = min(observation.enemy_missiles, key=lambda missile: norm(missile.position - own.position))
            away = own.position - locations.get(nearest.entity_id, nearest.position)
        if norm(away) < 1e-6:
            away = own.velocity if own.speed > 1.0 else observation.team_forward
        return rotate_horizontal(away, float(np.deg2rad(self.config.theta_evasion_deg)))

    def _keep_inside(self, observation: StepObservation, direction: np.ndarray) -> np.ndarray:
        if observation.d_out is None and observation.d_line is None:
            return unit(direction)
        position = observation.ownship.position
        horizontal = np.array([direction[0], direction[1], 0.0], dtype=np.float64)
        margin = 8000.0
        if observation.d_out is not None and abs(position[0]) > observation.d_out - margin:
            horizontal[0] += -np.sign(position[0])
        if observation.d_line is not None:
            along = float(np.dot(position[:2], unit(observation.team_forward)[:2]))
            if along > observation.d_line - margin:
                horizontal[:2] -= unit(observation.team_forward)[:2]
        if norm(horizontal) < 1e-8:
            return unit(direction)
        kept = unit(horizontal)
        return kept

    def _weapon_permit(self, observation: StepObservation, target, intent: str) -> np.ndarray:
        permit = np.zeros(NUM_WEAPONS, dtype=np.float64)
        own = observation.ownship
        if intent in ("EVADE", "NOTCH", "DRAG", "BEAM", "CRANK") or target is None:
            return permit
        if self.config.doctrine and self.config.tactic == "sniper" and intent == "WITHDRAW":
            return permit
        if not own.launchable or own.remaining_missiles <= 0:
            return permit
        if own.flying_missiles >= self.config.n_msl_simul:
            return permit
        engagement = normalized_engagement_range(
            own.position, target.position, self.config.r_head_m, self.config.r_tail_m
        )
        # 初期ルールベースは離脱中でも射程内なら撃つ。回避中は撃たない。
        if engagement <= self.config.k_shoot:
            permit[0] = 1.0
        return permit

    def _embed_target(self, own, target, slot: int, weapon_count: WeaponCountOutput) -> np.ndarray:
        embedding = np.zeros(8, dtype=np.float64)
        if target is None:
            return embedding
        offset = target.position - own.position
        distance = max(norm(offset), 1.0)
        embedding[0:3] = offset / distance
        embedding[3] = clip(distance / 100000.0, 0.0, 1.0)
        enemy_count = max(len(weapon_count.enemy_ids), 1)
        embedding[4] = 0.0 if enemy_count <= 1 else slot / (enemy_count - 1)
        ratios = {entity_id: ratio for entity_id, ratio in zip(weapon_count.enemy_ids, weapon_count.ratio)}
        embedding[5] = float(ratios.get(target.entity_id, 0.0))
        embedding[6] = 1.0 if target.alive else 0.0
        return embedding

    def _communicate(
        self, own, direction, aggressiveness, slot: int, enemy_count: int,
        intent, confidence, permit,
    ) -> CommunicationVector:
        values = np.zeros(COMM_DIM, dtype=np.float64)
        values[COMM_COVER] = 1.0 if intent in ("EVADE", "NOTCH", "BEAM") else 0.0
        values[COMM_SALVO] = 1.0 if permit[0] > 0.5 else 0.0
        if enemy_count <= 1:
            values[COMM_TARGET_SLOT] = 0.0
        else:
            values[COMM_TARGET_SLOT] = clip(float(slot) / float(enemy_count - 1), 0.0, 1.0)
        values[COMM_AGGRESSIVENESS] = clip(aggressiveness, -1.0, 1.0)
        aim = unit(direction)
        values[COMM_DIR_X:COMM_DIR_X + 3] = np.clip(aim, -1.0, 1.0)
        values[COMM_CONFIDENCE] = clip(confidence, 0.0, 1.0)
        return CommunicationVector(own.entity_id, values)


def match_command_target(observation: StepObservation, target_enemy) -> str:
    """command.target_enemy の方向と最も揃う敵を選ぶ。方向が無ければ先頭。"""
    enemies = observation.enemies
    if not enemies:
        return ""
    desired = np.asarray(target_enemy, dtype=np.float64).reshape(-1)
    if desired.size < 3 or norm(desired[:3]) < 0.5:
        return enemies[0].entity_id
    desired_u = unit(desired[:3])
    best = enemies[0]
    best_score = -2.0
    own = observation.ownship.position
    for enemy in enemies:
        direction = unit(enemy.position - own)
        score = float(np.dot(direction, desired_u))
        if score > best_score:
            best_score = score
            best = enemy
    return best.entity_id


class RuleBasedMicroAgent(MicroAgent):
    """target_pose への追従。発射は weapon_permit と機首整合の両方を満たすときだけ。"""

    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()

    def act(self, observation, prediction, danger, command) -> MicroAction:
        del prediction
        own = observation.ownship
        if command.has_target_pose:
            target_position = command.target_pose[:3]
            target_velocity = command.target_pose[3:6]
            offset = target_position - own.position
            distance = norm(offset)
            if distance > 1500.0:
                direction = unit(offset, own.forward)
            else:
                direction = unit(target_velocity, own.forward)
            desired_speed = max(norm(target_velocity), self.config.minimum_v)
        else:
            # target_pose なし。原点座標と「命令が無い」を区別し、現在の速度方向を維持する。
            direction = unit(own.velocity, own.forward)
            desired_speed = max(own.speed, self.config.minimum_v)
        direction = limit_heading_rate(direction, own.velocity, self.config.cmd_delta_az_deg)
        pitch, yaw, roll = self._attitude(own, direction, command.aggressiveness_scalar)
        accel = self._accel(own, desired_speed)
        launch = self._obey_weapon(own, command)
        return MicroAction(
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            accel=accel,
            launch=launch,
            target_id=self._target_id(observation, command),
            desired_direction=unit(direction),
            desired_speed=desired_speed,
        )

    def build_feedback(self, observation: StepObservation, danger: DangerOutput) -> FeedbackVector:
        own = observation.ownship
        initial = max(own.initial_missiles, 1)
        remaining_ratio = clip(own.remaining_missiles / initial, 0.0, 1.0)
        flying_ratio = clip(own.flying_missiles / max(self.config.n_msl_simul, 1), 0.0, 1.0)
        weapon_state = np.array(
            [
                remaining_ratio,
                1.0 if own.launchable else 0.0,
                flying_ratio,
                1.0 if own.remaining_missiles > 0 else 0.0,
            ],
            dtype=np.float64,
        )
        if weapon_state.shape != (WEAPON_STATE_DIM,):
            raise RuntimeError("weapon_state の長さが契約と一致しません")
        energy = specific_energy(own.position, own.velocity, own.altitude)
        energy_state = clip(energy / ENERGY_SCALE, 0.0, 3.0)
        return FeedbackVector(danger.danger_index, weapon_state, energy_state)

    def _attitude(self, own: OwnshipState, direction: np.ndarray, aggressiveness: float) -> tuple[float, float, float]:
        gain = 0.55 + 0.45 * (clip(aggressiveness, -1.0, 1.0) + 1.0) / 2.0
        forward_h = unit(np.array([own.forward[0], own.forward[1], 0.0]), own.forward)
        desired_h = unit(np.array([direction[0], direction[1], 0.0]), direction)
        heading_error = float(np.arctan2(
            np.cross(forward_h, desired_h)[2],
            np.clip(np.dot(forward_h, desired_h), -1.0, 1.0),
        ))
        current_path = float(np.arctan2(-own.velocity[2], max(np.hypot(own.velocity[0], own.velocity[1]), 1e-6)))
        desired_path = float(np.arctan2(-direction[2], max(np.hypot(direction[0], direction[1]), 1e-6)))
        pitch_error = desired_path - current_path
        roll = clip(1.2 * gain * heading_error, -1.0, 1.0)
        yaw = clip(0.8 * gain * heading_error, -1.0, 1.0)
        pitch = clip(1.4 * gain * pitch_error, -1.0, 1.0)
        if own.altitude < 800.0:
            pitch = max(pitch, 0.6)
        if own.altitude > 16000.0:
            pitch = min(pitch, -0.3)
        return pitch, yaw, roll

    def _accel(self, own: OwnshipState, desired_speed: float) -> float:
        if own.speed < self.config.minimum_v:
            return 1.0
        speed_error = clip((desired_speed - own.speed) / 30.0, -1.0, 1.0)
        throttle_bias = clip(2.0 * self.config.nominal_throttle - 1.0, -1.0, 1.0)
        return max(speed_error, throttle_bias)

    def _obey_weapon(self, own: OwnshipState, command: CommandVector) -> bool:
        if command.weapon_permit.shape[0] < 1 or command.weapon_permit[0] <= 0.5:
            return False
        if not own.launchable or own.remaining_missiles <= 0:
            return False
        if own.flying_missiles >= self.config.n_msl_simul:
            return False
        target_direction = command.target_enemy[:3]
        if norm(target_direction) < 0.5:
            return False
        alignment = float(np.dot(unit(own.forward), unit(target_direction)))
        return alignment >= float(np.cos(np.deg2rad(self.config.nose_align_deg)))

    def _target_id(self, observation: StepObservation, command: CommandVector) -> str:
        return match_command_target(observation, command.target_enemy)


class RuleBasedCentralizedCritic(CentralizedCritic):
    """戦闘ステップでは使わない。比エネルギーから脅威を引いたヒューリスティック価値。"""

    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()

    def evaluate(self, histories, predictions, threats, weapon_counts, truth=None) -> float:
        del truth
        if not histories:
            return 0.0
        total = 0.0
        for history, prediction, threat, weapons in zip(histories, predictions, threats, weapon_counts):
            own = history.latest.ownship
            energy = specific_energy(own.position, own.velocity, own.altitude) / ENERGY_SCALE
            total += energy - threat.threat_index - 0.05 * weapons.team_remaining
            total += 0.1 * prediction.mean_confidence
        return float(total / len(histories))


# --- learned/networks.py ---

"""エンティティ Transformer・時系列・CTDE Attention 付きネット。

連続量の最終層は 0 初期化。射撃許可と発射は同じ線形層のロジットで、
0 は閾値の手前なので未学習時は撃たない。ルール出力への残差加算ではない。
"""


import math

import torch
from torch import nn


HIDDEN = 128
ENTITY_MODEL_DIM = 64
ENTITY_HEADS = 4
ENTITY_LAYERS = 2
COMM_CONTEXT_DIM = 32


def _trunk(in_dim: int, hidden: int = HIDDEN) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
    )


def _zero_linear(in_dim: int, out_dim: int) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _as_batch(features: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if features.dim() == 1:
        return features.unsqueeze(0), True
    return features, False


class DeltaNet(nn.Module):
    """決定的ヘッド。危険度や方策の最終写像に使う。"""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = HIDDEN):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.trunk = _trunk(in_dim, hidden)
        self.head = _zero_linear(hidden, out_dim)

    def pre_activation(self, features: torch.Tensor) -> tuple[torch.Tensor, bool]:
        features, squeeze = _as_batch(features)
        return self.head(self.trunk(features)), squeeze

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        raw, squeeze = self.pre_activation(features)
        out = torch.tanh(raw)
        return out.reshape(-1) if squeeze else out


class EntityTransformer(nn.Module):
    """浅いエンティティ self-attention。可変機数・ミサイル集合向け。"""

    def __init__(
        self,
        token_dim: int,
        model_dim: int = ENTITY_MODEL_DIM,
        heads: int = ENTITY_HEADS,
        layers: int = ENTITY_LAYERS,
    ):
        super().__init__()
        self.token_dim = token_dim
        self.model_dim = model_dim
        self.input = nn.Linear(token_dim, model_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.pool_query = nn.Parameter(torch.zeros(model_dim))

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        tokens: [N, D] or [B, N, D]
        mask:   [N] or [B, N]  (True=有効)
        return: encoded same rank as tokens but model_dim, pooled [model_dim] or [B, model_dim]
        """
        single = tokens.dim() == 2
        if single:
            tokens = tokens.unsqueeze(0)
            if mask is not None and mask.dim() == 1:
                mask = mask.unsqueeze(0)
        if tokens.shape[1] == 0:
            pooled = tokens.new_zeros(tokens.shape[0], self.model_dim)
            encoded = tokens.new_zeros(tokens.shape[0], 0, self.model_dim)
            return (encoded.squeeze(0), pooled.squeeze(0)) if single else (encoded, pooled)
        x = self.input(tokens)
        key_padding = None
        if mask is not None:
            key_padding = ~mask.bool()
        encoded = self.encoder(x, src_key_padding_mask=key_padding)
        # 学習可能な query で pooling
        q = self.pool_query.view(1, 1, -1).expand(encoded.shape[0], -1, -1)
        scores = torch.matmul(q, encoded.transpose(1, 2)).squeeze(1) / math.sqrt(self.model_dim)
        if key_padding is not None:
            scores = scores.masked_fill(key_padding, -1e9)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.matmul(weights.unsqueeze(1), encoded).squeeze(1)
        if single:
            return encoded.squeeze(0), pooled.squeeze(0)
        return encoded, pooled


class MultiHeadCommAttention(nn.Module):
    """味方通信への多頭注意。出力は 0 初期化。"""

    def __init__(
        self,
        query_dim: int,
        comm_dim: int,
        out_dim: int = COMM_CONTEXT_DIM,
        model_dim: int = 64,
        heads: int = 4,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.model_dim = model_dim
        self.heads = heads
        self.head_dim = model_dim // heads
        self.query = nn.Linear(query_dim, model_dim)
        self.key = nn.Linear(comm_dim, model_dim)
        self.value = nn.Linear(comm_dim, model_dim)
        self.out = _zero_linear(model_dim, out_dim)

    def forward(
        self,
        query: torch.Tensor,
        comms: torch.Tensor,
        comm_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        single = query.dim() == 1
        if single:
            query = query.unsqueeze(0)
        batch = query.shape[0]
        if comms.dim() == 1:
            comms = comms.unsqueeze(0)
        empty = (
            comms.numel() == 0
            or (comms.dim() == 2 and comms.shape[0] == 0)
            or (comms.dim() == 3 and comms.shape[1] == 0)
        )
        if empty:
            out = query.new_zeros(batch, self.out_dim)
            return out.reshape(-1) if single else out
        if comms.dim() == 2:
            count = comms.shape[0]
            q = self.query(query).view(batch, self.heads, 1, self.head_dim)
            k = self.key(comms).view(1, count, self.heads, self.head_dim).permute(0, 2, 1, 3)
            v = self.value(comms).view(1, count, self.heads, self.head_dim).permute(0, 2, 1, 3)
            k = k.expand(batch, -1, -1, -1)
            v = v.expand(batch, -1, -1, -1)
            if comm_mask is not None and comm_mask.dim() == 1:
                comm_mask = comm_mask.unsqueeze(0).expand(batch, -1)
        else:
            if comms.shape[0] == 1 and batch > 1:
                comms = comms.expand(batch, -1, -1)
            count = comms.shape[1]
            q = self.query(query).view(batch, self.heads, 1, self.head_dim)
            k = self.key(comms).view(batch, count, self.heads, self.head_dim).permute(0, 2, 1, 3)
            v = self.value(comms).view(batch, count, self.heads, self.head_dim).permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        valid_rows = None
        if comm_mask is not None:
            valid = comm_mask.bool()
            if valid.dim() == 1:
                valid = valid.unsqueeze(0).expand(batch, -1)
            scores = scores.masked_fill(~valid[:, None, None, :], -1e9)
            valid_rows = valid.any(dim=-1)
            if bool((~valid_rows).any()):
                scores = scores.clone()
                scores[~valid_rows, :, :, 0] = 0
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(weights, v).reshape(batch, -1)
        out = self.out(context)
        if valid_rows is not None:
            out = out * valid_rows.to(out.dtype).unsqueeze(-1)
        return out.reshape(-1) if single else out


# 後方互換エイリアス
CommAttention = MultiHeadCommAttention


class MacroNet(nn.Module):
    """マクロ: 状況 MLP + エンティティ Transformer + 多頭通信注意。"""

    def __init__(
        self,
        feature_dim: int,
        residual_dim: int,
        comm_dim: int,
        entity_token_dim: int = 16,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.entity_encoder = EntityTransformer(entity_token_dim)
        self.attention = MultiHeadCommAttention(feature_dim + ENTITY_MODEL_DIM, comm_dim)
        policy_in = feature_dim + ENTITY_MODEL_DIM + self.attention.out_dim
        self.policy = DeltaNet(policy_in, residual_dim)

    def forward(
        self,
        features: torch.Tensor,
        comms: torch.Tensor,
        entities: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
        comm_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features, squeeze = _as_batch(features)
        batch = features.shape[0]
        if entities is None or (isinstance(entities, torch.Tensor) and entities.numel() == 0):
            pooled = features.new_zeros(batch, ENTITY_MODEL_DIM)
        else:
            if entities.dim() == 2:
                entities = entities.unsqueeze(0).expand(batch, -1, -1)
                if entity_mask is not None and entity_mask.dim() == 1:
                    entity_mask = entity_mask.unsqueeze(0).expand(batch, -1)
            _, pooled = self.entity_encoder(entities, entity_mask)
        # attention の query_dim は feature_dim + ENTITY_MODEL_DIM。
        # pooled を結合しないと 1452 vs 1516 の matmul エラーになる。
        query = torch.cat((features, pooled), dim=-1)
        context = self.attention(query, comms, comm_mask=comm_mask)
        if context.dim() == 1:
            context = context.unsqueeze(0)
        merged = torch.cat((features, pooled, context), dim=-1)
        raw, _policy_squeeze = self.policy.pre_activation(merged)
        out = torch.tanh(raw)
        permit = slice(MACRO_PERMIT_INDEX, MACRO_PERMIT_INDEX + NUM_WEAPONS)
        if out.shape[-1] >= MACRO_PERMIT_INDEX + NUM_WEAPONS:
            out = out.clone()
            out[..., permit] = raw[..., permit]
        return out.reshape(-1) if squeeze else out


class EntityResidualNet(nn.Module):
    """履歴条件付きエンティティ Transformer で機体・誘導弾ごとに 7 次元を出す。"""

    def __init__(
        self,
        history_dim: int,
        local_dim: int,
        hidden: int = HIDDEN,
        model_dim: int = ENTITY_MODEL_DIM,
    ):
        super().__init__()
        self.history_dim = history_dim
        self.local_dim = local_dim
        self.trunk = _trunk(history_dim, hidden)
        self.history_to_model = nn.Linear(hidden, model_dim)
        self.entity_encoder = EntityTransformer(local_dim + model_dim, model_dim=model_dim)
        self.head = nn.Linear(model_dim, 7)

    def forward(
        self,
        history: torch.Tensor,
        local: torch.Tensor,
        entity_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if local.dim() == 1:
            local = local.unsqueeze(0)
        if local.dim() == 2:
            shared = self.trunk(history.reshape(-1)).reshape(-1)
            conditioned = self.history_to_model(shared)
            conditioned = conditioned.unsqueeze(0).expand(local.shape[0], -1)
            tokens = torch.cat((local, conditioned), dim=-1)
            mask = torch.ones(local.shape[0], dtype=torch.bool, device=local.device)
            encoded, _ = self.entity_encoder(tokens, mask)
            return torch.tanh(self.head(encoded))
        if history.dim() == 1:
            history = history.unsqueeze(0).expand(local.shape[0], -1)
        shared = self.trunk(history)
        conditioned = self.history_to_model(shared).unsqueeze(1).expand(-1, local.shape[1], -1)
        tokens = torch.cat((local, conditioned), dim=-1)
        if entity_mask is None:
            entity_mask = torch.ones(local.shape[:2], dtype=torch.bool, device=local.device)
        encoded, _ = self.entity_encoder(tokens, entity_mask)
        return torch.tanh(self.head(encoded))


class DangerNet(nn.Module):
    """エンティティ Transformer + スカラー状況で危険度を出す。"""

    def __init__(
        self,
        token_dim: int,
        scalar_dim: int,
        flat_dim: int | None = None,
        hidden: int = HIDDEN,
    ):
        super().__init__()
        self.in_dim = int(flat_dim or scalar_dim)  # フラット経路の互換用
        self.token_dim = token_dim
        self.entity_encoder = EntityTransformer(token_dim)
        self.scalar = _trunk(scalar_dim, hidden // 2)
        self.head = _zero_linear(ENTITY_MODEL_DIM + hidden // 2, 1)
        # 旧バッファ互換: フラット特徴だけでも動かす
        self.flat_fallback = DeltaNet(self.in_dim, 1)

    def forward(
        self,
        features: torch.Tensor | None = None,
        tokens: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        scalars: torch.Tensor | None = None,
        logits: bool = False,
    ) -> torch.Tensor:
        if tokens is None or (isinstance(tokens, torch.Tensor) and tokens.numel() == 0):
            # BC 旧形式: features 全体を使う
            assert features is not None
            raw, squeeze = self.flat_fallback.pre_activation(features)
            out = raw if logits else torch.tanh(raw)
            return out.reshape(-1) if squeeze else out
        if scalars is None:
            assert features is not None
            scalars = features
        _, pooled = self.entity_encoder(tokens, mask)
        scalars, squeeze = _as_batch(scalars)
        if pooled.dim() == 1:
            pooled = pooled.unsqueeze(0).expand(scalars.shape[0], -1)
        body = torch.cat((pooled, self.scalar(scalars)), dim=-1)
        raw = self.head(body)
        out = raw if logits else torch.tanh(raw)
        return out.reshape(-1) if squeeze or out.numel() == 1 else out


class MicroNet(nn.Module):
    """自機と command だけのミクロ方策。発射次元は tanh せずロジットのまま返す。"""

    def __init__(self, feature_dim: int, action_dim: int, step_dim: int, hidden: int = HIDDEN):
        super().__init__()
        self.in_dim = feature_dim
        self.out_dim = action_dim
        self.step_dim = step_dim
        self.trunk = _trunk(feature_dim, hidden)
        self.head = _zero_linear(hidden, action_dim)

    def forward(
        self,
        features: torch.Tensor,
        history_seq: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del history_seq, lengths
        features, squeeze = _as_batch(features)
        raw = self.head(self.trunk(features))
        out = torch.tanh(raw)
        if out.shape[-1] > MICRO_LAUNCH_INDEX:
            out = out.clone()
            out[..., MICRO_LAUNCH_INDEX] = raw[..., MICRO_LAUNCH_INDEX]
        return out.reshape(-1) if squeeze else out


class ValueNet(nn.Module):
    """フラット価値（後方互換）。"""

    def __init__(self, in_dim: int, hidden: int = HIDDEN):
        super().__init__()
        self.in_dim = in_dim
        self.trunk = _trunk(in_dim, hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features, squeeze = _as_batch(features)
        out = self.head(self.trunk(features)).reshape(-1)
        return out.reshape(()) if squeeze else out


class CriticNet(nn.Module):
    """エージェント横断 Attention の CTDE クリティック。"""

    def __init__(self, agent_dim: int, hidden: int = HIDDEN, model_dim: int = ENTITY_MODEL_DIM):
        super().__init__()
        self.agent_dim = agent_dim
        self.flat_dim = critic_feature_dim()
        self.in_dim = self.flat_dim  # critic_features と同じ長さ（互換）
        self.model_dim = model_dim
        self.input = nn.Linear(agent_dim, model_dim)
        self.attn = nn.MultiheadAttention(model_dim, num_heads=4, batch_first=True, dropout=0.0)
        self.norm = nn.LayerNorm(model_dim)
        self.trunk = _trunk(model_dim, hidden)
        self.head = nn.Linear(hidden, 1)
        self.flat_fallback = ValueNet(self.flat_dim, hidden=hidden)
        self.truth_head = nn.Linear(GLOBAL_TRUTH_DIM, 1, bias=False)
        nn.init.zeros_(self.truth_head.weight)

    def forward(
        self,
        features: torch.Tensor | None = None,
        agent_rows: torch.Tensor | None = None,
        agent_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if agent_rows is None or agent_rows.numel() == 0:
            assert features is not None
            return self.flat_fallback(features)
        single_agent_set = agent_rows.dim() == 2
        if single_agent_set:
            agent_rows = agent_rows.unsqueeze(0)
            if agent_mask is not None and agent_mask.dim() == 1:
                agent_mask = agent_mask.unsqueeze(0)
        x = self.input(agent_rows)
        key_padding = None if agent_mask is None else ~agent_mask.bool()
        attended, _ = self.attn(x, x, x, key_padding_mask=key_padding, need_weights=False)
        x = self.norm(x + attended)
        if agent_mask is not None:
            weights = agent_mask.float().unsqueeze(-1)
            pooled = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        else:
            pooled = x.mean(dim=1)
        out = self.head(self.trunk(pooled)).reshape(-1)
        if features is not None and int(features.shape[-1]) >= GLOBAL_TRUTH_DIM:
            tail = features[..., -GLOBAL_TRUTH_DIM:]
            if tail.dim() == 1:
                tail = tail.unsqueeze(0)
            extra = self.truth_head(tail).reshape(-1)
            if extra.numel() != out.numel():
                extra = extra[:1].expand_as(out)
            out = out + extra
        return out.reshape(()) if single_agent_set else out


# --- learned/features.py ---

"""学習モデルへ渡す固定長ベクトル。

他機・誘導弾の位置は直交座標にせず、次の順で固定する。
高度、水平方位の sin と cos、自機の進行方向に対する仰角の sin と cos、
水平面に対する仰角の sin と cos、距離、進行方向のコサイン類似度、
相手速度、接近率、生存、在席。
方位は北から東向きを正とする。距離は 1e5 m、高度は 20000 m、
機体の速度と接近率は 400 m/s、誘導弾は 800 m/s で割る。
敵護衛機は探知した敵機とは別スロットに、同じ並びで入れる。
"""


import numpy as np


ALTITUDE_SCALE = 20000.0
RANGE_SCALE = 1e5
AIR_SPEED_SCALE = 400.0
MISSILE_SPEED_SCALE = 800.0
POSE_OFFSET_SCALE = 20000.0
POSE_VELOCITY_SCALE = 400.0

OWN_DIM = 11
TRACK_DIM = 13
ENEMY_MISSILE_DIM = 14
FRIEND_MISSILE_DIM = 13
FENCE_DIM = 4
LOCAL_DIM = 16
KIND_INDEX = {
    "ownship": 0,
    "ally": 1,
    "enemy": 2,
    "enemy_missile": 3,
    "friend_missile": 4,
}


def step_dim() -> int:
    return (
        OWN_DIM
        + TRACK_DIM * MAX_ALLY_AIRCRAFT
        + TRACK_DIM * MAX_ENEMY_AIRCRAFT
        + TRACK_DIM * MAX_ENEMY_ESCORTS
        + ENEMY_MISSILE_DIM * MAX_ENEMY_MISSILES
        + FRIEND_MISSILE_DIM * MAX_FRIEND_MISSILES
        + 3
        + FENCE_DIM
    )


def history_dim() -> int:
    return step_dim() * 2 + 1


DANGER_CONTEXT_DIM = 3
DANGER_SCALAR_DIM = 2 + 3 + 1 + DANGER_CONTEXT_DIM
GLOBAL_TRUTH_DIM = 4


def danger_feature_dim() -> int:
    return step_dim() + 2 + 3 + 1 + DANGER_CONTEXT_DIM


def macro_feature_dim(grid_size: int) -> int:
    return history_dim() + 2 + 2 + MAX_ENEMY_AIRCRAFT + 1 + WEAPON_STATE_DIM + 1 + 3 + grid_size + grid_size


def micro_feature_dim() -> int:
    """自機、境界までの残り距離、危険度、command、target_pose の有無。"""
    return OWN_DIM + FENCE_DIM + 1 + 6 + TARGET_ENEMY_DIM + 1 + NUM_WEAPONS + 1


def critic_aircraft_dim() -> int:
    return history_dim() + 2 + 2 + MAX_ENEMY_AIRCRAFT + 3


def critic_feature_dim() -> int:
    return critic_aircraft_dim() * 2 + 1 + GLOBAL_TRUTH_DIM


def encode_history(history: ObservationHistory) -> np.ndarray:
    latest = encode_step(history.latest)
    if len(history.steps) >= 2:
        previous = encode_step(history.steps[-2])
    else:
        previous = np.zeros_like(latest)
    dt = np.array([min(max(history.latest.dt, 0.0), 5.0) / 5.0], dtype=np.float64)
    return _cat((latest, previous, dt), history_dim())


def _own_vector(own: OwnshipState) -> np.ndarray:
    heading, flight_path = _motion_direction(own.velocity, own.forward)
    flight_sin, flight_cos = _sincos(flight_path)
    initial = max(own.initial_missiles, 1)
    return np.array(
        [
            own.altitude / ALTITUDE_SCALE,
            heading[0],
            heading[1],
            flight_sin,
            flight_cos,
            own.speed / AIR_SPEED_SCALE,
            min(max(own.remaining_missiles / initial, 0.0), 1.0),
            1.0 if own.launchable else 0.0,
            min(own.flying_missiles / 4.0, 1.0),
            min(max(own.fuel_remaining / 5000.0, 0.0), 1.0),
            1.0 if own.alive else 0.0,
        ],
        dtype=np.float64,
    )


def _boundary_margin(step: StepObservation) -> np.ndarray:
    """自機から防衛ラインと場外境界までの残り距離。正が内側、負が越えている。"""
    position = np.asarray(step.ownship.position, dtype=np.float64)
    forward = np.asarray(step.team_forward, dtype=np.float64)
    horizontal = float(np.hypot(forward[0], forward[1]))
    if horizontal < 1e-6:
        ahead = np.array([0.0, 1.0], dtype=np.float64)
    else:
        ahead = np.array([forward[0] / horizontal, forward[1] / horizontal], dtype=np.float64)
    along = float(position[0] * ahead[0] + position[1] * ahead[1])
    if step.d_line is None:
        line_margin = 0.0
        line_known = 0.0
    else:
        line_margin = (float(step.d_line) - along) / RANGE_SCALE
        line_known = 1.0
    if step.d_out is None:
        out_margin = 0.0
        out_known = 0.0
    else:
        out_margin = (float(step.d_out) - abs(float(position[0]))) / RANGE_SCALE
        out_known = 1.0
    return np.array(
        [
            float(np.clip(line_margin, -2.0, 2.0)),
            line_known,
            float(np.clip(out_margin, -2.0, 2.0)),
            out_known,
        ],
        dtype=np.float64,
    )


def encode_step(step: StepObservation) -> np.ndarray:
    own = step.ownship
    own_vec = _own_vector(own)
    allies = _pad(
        step.allies,
        MAX_ALLY_AIRCRAFT,
        TRACK_DIM,
        lambda item: _track(item, own, AIR_SPEED_SCALE),
    )
    enemies = _pad(
        step.enemies,
        MAX_ENEMY_AIRCRAFT,
        TRACK_DIM,
        lambda item: _track(item, own, AIR_SPEED_SCALE),
    )
    escorts = _pad(
        step.enemy_escorts,
        MAX_ENEMY_ESCORTS,
        TRACK_DIM,
        lambda item: _track(item, own, AIR_SPEED_SCALE),
    )
    missiles = _pad(
        step.enemy_missiles,
        MAX_ENEMY_MISSILES,
        ENEMY_MISSILE_DIM,
        lambda item: _enemy_missile(item, own),
    )
    friends = _pad(
        step.friend_missiles,
        MAX_FRIEND_MISSILES,
        FRIEND_MISSILE_DIM,
        lambda item: _track(item, own, MISSILE_SPEED_SCALE),
    )
    fence = _boundary_margin(step)
    return _cat(
        (own_vec, allies, enemies, escorts, missiles, friends, step.team_forward, fence),
        step_dim(),
    )


def entity_local(kind: str, position: np.ndarray, velocity: np.ndarray, ownship: OwnshipState) -> np.ndarray:
    one_hot = np.zeros(5, dtype=np.float64)
    index = KIND_INDEX.get(kind)
    if index is not None:
        one_hot[index] = 1.0
    geometry = _geometry(position, velocity, ownship, AIR_SPEED_SCALE)
    return _cat((geometry, one_hot), LOCAL_DIM)


def build_entity_tokens(observation: StepObservation) -> tuple[np.ndarray, np.ndarray]:
    """観測からエンティティトークンと有効マスクを作る。"""
    own = observation.ownship
    rows = [("ownship", own.entity_id, own.position, own.velocity)]
    for ally in observation.allies:
        rows.append(("ally", ally.entity_id, ally.position, ally.velocity))
    seen_enemies = set()
    for enemy in observation.enemies:
        rows.append(("enemy", enemy.entity_id, enemy.position, enemy.velocity))
        seen_enemies.add(enemy.entity_id)
    for escort in observation.enemy_escorts:
        if escort.entity_id in seen_enemies:
            continue
        rows.append(("enemy", escort.entity_id, escort.position, escort.velocity))
    for missile in observation.enemy_missiles:
        rows.append(("enemy_missile", missile.entity_id, missile.position, missile.velocity))
    for missile in observation.friend_missiles:
        rows.append(("friend_missile", missile.entity_id, missile.position, missile.velocity))
    if not rows:
        return np.zeros((0, LOCAL_DIM), dtype=np.float64), np.zeros((0,), dtype=np.bool_)
    tokens = np.stack([entity_local(kind, pos, vel, own) for kind, _i, pos, vel in rows])
    mask = np.ones(len(rows), dtype=np.bool_)
    return tokens, mask


def _los_collision_factor(observation: StepObservation) -> float:
    """最小の LOS レート。0 に近いほど衝突コースで、特徴量は 1 に近い。"""
    missiles = observation.enemy_missiles
    if not missiles:
        return 0.0
    smallest = min(float(np.linalg.norm(missile.direction_rate)) for missile in missiles)
    return float(np.exp(-smallest / 0.05))


def _danger_context(observation: StepObservation | None, prediction: StatePrediction) -> np.ndarray:
    """自機エネルギー、敵側との比、MWS の衝突コース度。"""
    if observation is None:
        return np.zeros(DANGER_CONTEXT_DIM, dtype=np.float64)
    own = observation.ownship
    own_energy = max(0.0, specific_energy(own.position, own.velocity, own.altitude))
    enemy = max(0.0, float(prediction.enemy_energy_total))
    missile = max(0.0, float(prediction.enemy_missile_energy_total))
    relative = own_energy / (own_energy + enemy + missile + 1.0)
    return np.array(
        [own_energy / ENERGY_SCALE, relative, _los_collision_factor(observation)],
        dtype=np.float64,
    )


def danger_scalars(
    prediction: StatePrediction,
    threat: ThreatOutput,
    aggressiveness: float,
    observation: StepObservation | None = None,
) -> np.ndarray:
    return _cat(
        (
            _threat_summary(threat),
            _prediction_summary(prediction),
            np.array([min(max(aggressiveness, -1.0), 1.0)], dtype=np.float64),
            _danger_context(observation, prediction),
        ),
        DANGER_SCALAR_DIM,
    )


def encode_history_sequence(history: ObservationHistory, max_len: int = 8) -> np.ndarray:
    """時系列ミクロ用。古い順に最大 max_len ステップ。"""
    steps = list(history.steps[-max_len:])
    if not steps:
        return np.zeros((0, step_dim()), dtype=np.float64)
    return np.stack([encode_step(step) for step in steps])


def critic_agent_rows(histories, predictions, threats, weapon_counts) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for history, prediction, threat, weapons in zip(histories, predictions, threats, weapon_counts):
        ratios = np.zeros(MAX_ENEMY_AIRCRAFT, dtype=np.float64)
        count = min(len(weapons.ratio), MAX_ENEMY_AIRCRAFT)
        if count:
            ratios[:count] = weapons.ratio[:count]
        rows.append(
            _cat(
                (
                    encode_history(history),
                    _threat_summary(threat),
                    np.array([weapons.team_ratio, weapons.team_remaining / 32.0], dtype=np.float64),
                    ratios,
                    _prediction_summary(prediction),
                ),
                critic_aircraft_dim(),
            )
        )
    if not rows:
        return np.zeros((0, critic_aircraft_dim()), dtype=np.float64), np.zeros((0,), dtype=np.bool_)
    stacked = np.stack(rows)
    return stacked, np.ones(len(rows), dtype=np.bool_)


def danger_features(
    history: ObservationHistory,
    prediction: StatePrediction,
    threat: ThreatOutput,
    aggressiveness: float,
) -> np.ndarray:
    return _cat(
        (
            encode_step(history.latest),
            _threat_summary(threat),
            _prediction_summary(prediction),
            np.array([min(max(aggressiveness, -1.0), 1.0)], dtype=np.float64),
            _danger_context(history.latest, prediction),
        ),
        danger_feature_dim(),
    )


def macro_features(
    history: ObservationHistory,
    prediction: StatePrediction,
    threat: ThreatOutput,
    weapon_count: WeaponCountOutput,
    danger_batch: tuple[DangerOutput, ...],
    feedback: FeedbackVector,
    grid: np.ndarray,
) -> np.ndarray:
    ratios = np.zeros(MAX_ENEMY_AIRCRAFT, dtype=np.float64)
    count = min(len(weapon_count.ratio), MAX_ENEMY_AIRCRAFT)
    if count:
        ratios[:count] = weapon_count.ratio[:count]
    dangers = np.zeros(len(grid), dtype=np.float64)
    for index, danger in enumerate(danger_batch[: len(grid)]):
        dangers[index] = danger.danger_index
    return _cat(
        (
            encode_history(history),
            _threat_summary(threat),
            np.array([weapon_count.team_ratio, weapon_count.team_remaining / 32.0], dtype=np.float64),
            ratios,
            np.array([feedback.danger_index], dtype=np.float64),
            feedback.weapon_state,
            np.array([feedback.energy_state], dtype=np.float64),
            _prediction_summary(prediction),
            dangers,
            np.asarray(grid, dtype=np.float64),
        ),
        macro_feature_dim(len(grid)),
    )


def _into_team_frame(vector: np.ndarray, team_forward: np.ndarray) -> np.ndarray:
    """水平成分を、陣営の前進方向が +北、その右が +東になる軸へ回す。"""
    vec = np.asarray(vector, dtype=np.float64).copy()
    forward = np.asarray(team_forward, dtype=np.float64)
    horizontal = float(np.hypot(forward[0], forward[1]))
    if horizontal < 1e-6 or vec.shape[0] < 2:
        return vec
    north, east = float(forward[0] / horizontal), float(forward[1] / horizontal)
    along = vec[0] * north + vec[1] * east
    side = vec[0] * (-east) + vec[1] * north
    vec[0] = along
    vec[1] = side
    return vec


def _heading_in_team(sin_east: float, cos_north: float, team_forward: np.ndarray) -> tuple[float, float]:
    framed = _into_team_frame(np.array([cos_north, sin_east, 0.0], dtype=np.float64), team_forward)
    return float(framed[1]), float(framed[0])


def micro_features(
    observation: StepObservation,
    prediction: StatePrediction,
    danger: DangerOutput,
    command,
) -> np.ndarray:
    del prediction
    own = observation.ownship
    has_pose = bool(getattr(command, "has_target_pose", True))
    if has_pose:
        offset = (
            np.asarray(command.target_pose[:3], dtype=np.float64) - np.asarray(own.position, dtype=np.float64)
        ) / POSE_OFFSET_SCALE
        velocity = np.asarray(command.target_pose[3:6], dtype=np.float64) / POSE_VELOCITY_SCALE
        pose = np.concatenate([np.clip(offset, -1.0, 1.0), np.clip(velocity, -1.0, 1.0)])
    else:
        pose = np.zeros(6, dtype=np.float64)
    team = observation.team_forward
    pose[:3] = _into_team_frame(pose[:3], team)
    pose[3:6] = _into_team_frame(pose[3:6], team)
    enemy = np.asarray(command.target_enemy, dtype=np.float64).copy()
    enemy[:3] = _into_team_frame(enemy[:3], team)
    own_vec = _own_vector(own)
    own_vec[1], own_vec[2] = _heading_in_team(float(own_vec[1]), float(own_vec[2]), team)
    return _cat(
        (
            own_vec,
            _boundary_margin(observation),
            np.array([float(danger.danger_index)], dtype=np.float64),
            pose,
            enemy,
            np.array([float(command.aggressiveness_scalar)], dtype=np.float64),
            command.weapon_permit,
            np.array([1.0 if has_pose else 0.0], dtype=np.float64),
        ),
        micro_feature_dim(),
    )


def global_truth_features(truth: dict | None) -> np.ndarray:
    """訓練時だけの俯瞰量。戦闘中はゼロで、部分観測のまま評価できる。"""
    if not truth:
        return np.zeros(GLOBAL_TRUTH_DIM, dtype=np.float64)
    return np.array(
        [
            float(truth.get("seen_enemies", 0.0)) / 8.0,
            float(truth.get("missed_enemies", 0.0)) / 8.0,
            float(truth.get("stealth_allies", 0.0)) / 4.0,
            1.0,
        ],
        dtype=np.float64,
    )


def critic_features(histories, predictions, threats, weapon_counts, truth: dict | None = None) -> np.ndarray:
    rows = []
    for history, prediction, threat, weapons in zip(histories, predictions, threats, weapon_counts):
        ratios = np.zeros(MAX_ENEMY_AIRCRAFT, dtype=np.float64)
        count = min(len(weapons.ratio), MAX_ENEMY_AIRCRAFT)
        if count:
            ratios[:count] = weapons.ratio[:count]
        rows.append(
            _cat(
                (
                    encode_history(history),
                    _threat_summary(threat),
                    np.array([weapons.team_ratio, weapons.team_remaining / 32.0], dtype=np.float64),
                    ratios,
                    _prediction_summary(prediction),
                ),
                critic_aircraft_dim(),
            )
        )
    width = critic_aircraft_dim()
    if not rows:
        mean = np.zeros(width, dtype=np.float64)
        maximum = np.zeros(width, dtype=np.float64)
        used = 0
    else:
        stacked = np.stack(rows)
        mean = stacked.mean(axis=0)
        maximum = stacked.max(axis=0)
        used = len(rows)
    return _cat(
        (mean, maximum, np.array([used / 4.0], dtype=np.float64), global_truth_features(truth)),
        critic_feature_dim(),
    )


def _track(entity, ownship: OwnshipState, speed_scale: float) -> np.ndarray:
    geometry = _geometry(entity.position, entity.velocity, ownship, speed_scale)
    return np.concatenate([geometry, [1.0 if entity.alive else 0.0, 1.0]])


def _enemy_missile(missile, ownship: OwnshipState) -> np.ndarray:
    body = _track(missile, ownship, MISSILE_SPEED_SCALE)
    return np.concatenate([body, [1.0 if missile.range_known else 0.0]])


def _geometry(
    position: np.ndarray,
    velocity: np.ndarray,
    ownship: OwnshipState,
    speed_scale: float,
) -> np.ndarray:
    """高度、方位の sin/cos、二つの仰角の sin/cos、距離、コサイン類似度、速度、接近率。"""
    target = np.asarray(position, dtype=np.float64)
    target_velocity = np.asarray(velocity, dtype=np.float64)
    altitude = _altitude(target, ownship)
    delta_north = float(target[0] - ownship.position[0])
    delta_east = float(target[1] - ownship.position[1])
    delta_up = altitude - float(ownship.altitude)
    horizontal = float(np.hypot(delta_north, delta_east))
    distance = float(np.sqrt(horizontal * horizontal + delta_up * delta_up))
    bearing = _bearing_sincos(delta_north, delta_east, horizontal)
    horizontal_elevation = float(np.arctan2(delta_up, horizontal))
    _, flight_path = _motion_direction(ownship.velocity, ownship.forward)
    relative_sin, relative_cos = _sincos(horizontal_elevation - flight_path)
    horizontal_sin, horizontal_cos = _sincos(horizontal_elevation)
    cosine = _cosine(ownship.velocity, ownship.forward, target_velocity)
    speed = float(np.linalg.norm(target_velocity))
    if distance < 1.0:
        closing = 0.0
    else:
        line_of_sight = np.array(
            [delta_north / distance, delta_east / distance, -delta_up / distance],
            dtype=np.float64,
        )
        relative_velocity = target_velocity - np.asarray(ownship.velocity, dtype=np.float64)
        closing = -float(np.dot(line_of_sight, relative_velocity))
    scale = max(float(speed_scale), 1.0)
    return np.array(
        [
            altitude / ALTITUDE_SCALE,
            bearing[0],
            bearing[1],
            relative_sin,
            relative_cos,
            horizontal_sin,
            horizontal_cos,
            distance / RANGE_SCALE,
            cosine,
            speed / scale,
            closing / scale,
        ],
        dtype=np.float64,
    )


def _altitude(position: np.ndarray, ownship: OwnshipState) -> float:
    """自機高度と z の差を保ったまま、相手の高度[m]を返す。"""
    bias = float(ownship.altitude) + float(ownship.position[2])
    return float(-position[2]) + bias


def _motion_direction(velocity: np.ndarray, fallback: np.ndarray) -> tuple[np.ndarray, float]:
    """進行方位の sin・cos と、水平面から上向きを正とした進行角。"""
    vel = np.asarray(velocity, dtype=np.float64)
    if float(np.linalg.norm(vel)) < 1e-3:
        vel = np.asarray(fallback, dtype=np.float64)
    horizontal = float(np.hypot(vel[0], vel[1]))
    bearing = _bearing_sincos(float(vel[0]), float(vel[1]), horizontal)
    return bearing, float(np.arctan2(-float(vel[2]), horizontal))


def _bearing_sincos(north: float, east: float, horizontal: float) -> np.ndarray:
    """北から東向きを正とした方位の sin、cos。水平成分が無いときは 0。"""
    if horizontal < 1e-6:
        return np.zeros(2, dtype=np.float64)
    return np.array([east / horizontal, north / horizontal], dtype=np.float64)


def _sincos(radians: float) -> tuple[float, float]:
    return float(np.sin(radians)), float(np.cos(radians))


def _cosine(own_velocity: np.ndarray, own_forward: np.ndarray, target_velocity: np.ndarray) -> float:
    own = _unit(own_velocity)
    if own is None:
        own = _unit(own_forward)
    target = _unit(target_velocity)
    if own is None or target is None:
        return 0.0
    return float(np.clip(np.dot(own, target), -1.0, 1.0))


def _unit(vector: np.ndarray) -> np.ndarray | None:
    array = np.asarray(vector, dtype=np.float64)
    length = float(np.linalg.norm(array))
    if length < 1e-3:
        return None
    return array / length


def _threat_summary(threat: ThreatOutput) -> np.ndarray:

    return np.array([threat.threat_index, threat.missile_energy / ENERGY_SCALE], dtype=np.float64)


def _prediction_summary(prediction: StatePrediction) -> np.ndarray:

    return np.array(
        [
            prediction.mean_confidence,
            prediction.enemy_energy_total / ENERGY_SCALE,
            prediction.enemy_missile_energy_total / ENERGY_SCALE,
        ],
        dtype=np.float64,
    )


def _pad(items, limit: int, width: int, encode) -> np.ndarray:
    rows = [encode(item) for item in list(items)[:limit]]
    while len(rows) < limit:
        rows.append(np.zeros(width, dtype=np.float64))
    return np.concatenate(rows)


def _cat(parts, expected: int) -> np.ndarray:
    vectors = [np.asarray(part, dtype=np.float64).reshape(-1) for part in parts]
    packed = np.concatenate(vectors) if vectors else np.zeros(0, dtype=np.float64)
    if packed.shape != (expected,):
        raise RuntimeError(f"特徴量の長さは {expected} である必要があります（実際は {packed.shape[0]}）")
    return np.nan_to_num(packed, nan=0.0, posinf=0.0, neginf=0.0)


# --- learned/projection.py ---

"""ネットワーク出力を契約の値域に射影する。学習モデルはここだけで全判断を出す。"""


import numpy as np


PREDICTION_OFFSET_SCALE = 50000.0
AIR_SPEED_DECODE = 400.0
MISSILE_SPEED_DECODE = 800.0

MACRO_OUTPUT_DIM = POSE_DIM + TARGET_ENEMY_DIM + 1 + NUM_WEAPONS + COMM_DIM
MICRO_OUTPUT_DIM = 9
PREDICTION_ENTITY_DIM = 7

# 後方互換の別名
MACRO_RESIDUAL_DIM = MACRO_OUTPUT_DIM
MICRO_RESIDUAL_DIM = MICRO_OUTPUT_DIM
PREDICTION_RESIDUAL_DIM = PREDICTION_ENTITY_DIM


def decode_macro(raw: np.ndarray, source_id: str, own_position: np.ndarray, stage: int) -> MacroOutput:
    raw = _shaped(raw, MACRO_OUTPUT_DIM, "macro")
    pose = np.concatenate([
        np.asarray(own_position, dtype=np.float64) + raw[0:3] * POSE_OFFSET_SCALE,
        raw[3:6] * POSE_VELOCITY_SCALE,
    ])
    enemy = np.asarray(raw[6:14], dtype=np.float64).copy()
    enemy[:3] = _unit_or_zero(enemy[:3])
    enemy[3:7] = _unit_from_tanh(enemy[3:7])
    enemy[7] = clip(float(enemy[7]), -1.0, 1.0)
    aggressiveness = clip(float(raw[14]), -1.0, 1.0)
    logits = np.asarray(raw[MACRO_PERMIT_INDEX:MACRO_PERMIT_INDEX + NUM_WEAPONS], dtype=np.float64)
    permit = (logits > 0.0).astype(np.float64)
    if float(np.sum(permit)) > 1.0:
        one_hot = np.zeros_like(permit)
        one_hot[int(np.argmax(logits))] = 1.0
        permit = one_hot
    values = np.asarray(raw[MACRO_PERMIT_INDEX + NUM_WEAPONS:], dtype=np.float64).copy()
    for index in (COMM_COVER, COMM_SALVO, COMM_TARGET_SLOT, COMM_CONFIDENCE):
        values[index] = float(_unit_from_tanh(values[index]))
    values[COMM_AGGRESSIVENESS] = clip(float(values[COMM_AGGRESSIVENESS]), -1.0, 1.0)
    values[4:7] = np.clip(values[4:7], -1.0, 1.0)
    if stage <= 1:
        values[COMM_COVER] = 1.0 if values[COMM_COVER] > 0.5 else 0.0
        values[COMM_SALVO] = 1.0 if values[COMM_SALVO] > 0.5 else 0.0
    return MacroOutput(
        CommunicationVector(source_id, values),
        CommandVector(pose, enemy, aggressiveness, permit),
    )


def _tanh_unit(value) -> np.ndarray:
    """[0, 1] を tanh の値域 [-1, 1] に写す。"""
    return np.clip(np.asarray(value, dtype=np.float64), 0.0, 1.0) * 2.0 - 1.0


def _unit_from_tanh(value) -> np.ndarray:
    """tanh 出力を [0, 1] に戻す。0 は 0.5 になり、負側を切り捨てない。"""
    clipped = np.clip(np.asarray(value, dtype=np.float64), -1.0, 1.0)
    return np.clip(0.5 * (clipped + 1.0), 0.0, 1.0)


def encode_macro_target(output: MacroOutput, own_position: np.ndarray) -> np.ndarray:
    pose = output.command.target_pose
    offset = (pose[:3] - np.asarray(own_position, dtype=np.float64)) / POSE_OFFSET_SCALE
    velocity = pose[3:6] / POSE_VELOCITY_SCALE
    enemy = np.asarray(output.command.target_enemy, dtype=np.float64).copy()
    enemy[3:7] = _tanh_unit(enemy[3:7])
    values = np.asarray(output.communication.values, dtype=np.float64).copy()
    for index in (COMM_COVER, COMM_SALVO, COMM_TARGET_SLOT, COMM_CONFIDENCE):
        values[index] = float(_tanh_unit(values[index]))
    raw = np.concatenate([
        np.clip(offset, -1.0, 1.0),
        np.clip(velocity, -1.0, 1.0),
        enemy,
        np.array([output.command.aggressiveness_scalar], dtype=np.float64),
        np.asarray(output.command.weapon_permit, dtype=np.float64),
        values,
    ])
    return raw.astype(np.float64)


def decode_micro(raw: np.ndarray, weapon_permit: np.ndarray, target_id: str = "") -> MicroAction:
    raw = _shaped(raw, MICRO_OUTPUT_DIM, "micro")
    attitude = np.clip(raw[0:4], -1.0, 1.0)
    direction = raw[4:7]
    if norm(direction) < 1e-8:
        direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    speed = max(float(100.0 + (raw[7] + 1.0) * 0.5 * 200.0), 1.0)
    launch = bool(raw[8] > 0.0)
    if float(np.asarray(weapon_permit).reshape(-1)[0]) <= 0.5:
        launch = False
    return MicroAction(
        pitch=float(attitude[0]),
        yaw=float(attitude[1]),
        roll=float(attitude[2]),
        accel=float(attitude[3]),
        launch=launch,
        target_id=str(target_id),
        desired_direction=unit(direction),
        desired_speed=speed,
    )


def encode_micro_target(action: MicroAction) -> np.ndarray:
    speed = clip((float(action.desired_speed) - 100.0) / 200.0, 0.0, 1.0) * 2.0 - 1.0
    return np.array(
        [
            action.pitch,
            action.yaw,
            action.roll,
            action.accel,
            *unit(action.desired_direction),
            speed,
            1.0 if action.launch else -1.0,
        ],
        dtype=np.float64,
    )


def _imitation_bce(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    weight = pred.new_full((), float(FIRE_POS_WEIGHT))
    return torch.nn.functional.binary_cross_entropy_with_logits(pred, label, pos_weight=weight)


def macro_imitation_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """連続チャネルは二乗誤差、射撃許可はロジットの BCE。"""
    if pred.dim() == 1:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    permit = slice(MACRO_PERMIT_INDEX, MACRO_PERMIT_INDEX + NUM_WEAPONS)
    mask = torch.ones(pred.shape[-1], dtype=torch.bool, device=pred.device)
    mask[permit] = False
    mse = torch.mean((pred[..., mask] - target[..., mask]) ** 2)
    label = target[..., permit].clamp(0.0, 1.0)
    return mse + _imitation_bce(pred[..., permit], label)


def micro_imitation_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """fromDirAndVel が使う加速度・方向だけを回帰し、発射は Bernoulli の BCE。"""
    if pred.dim() == 1:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    flight = list(MICRO_FLIGHT_INDICES)
    mse = torch.mean((pred[..., flight] - target[..., flight]) ** 2)
    label = (target[..., MICRO_LAUNCH_INDEX] > 0).to(dtype=pred.dtype)
    return mse + _imitation_bce(pred[..., MICRO_LAUNCH_INDEX], label)


def decode_prediction(
    raw: np.ndarray,
    kinds: tuple[str, ...],
    entity_ids: tuple[str, ...],
    ownship_position: np.ndarray,
    ownship_altitude: float,
    horizon_s: float,
) -> StatePrediction:
    rows = np.asarray(raw, dtype=np.float64).reshape(len(entity_ids), PREDICTION_ENTITY_DIM)
    bias = float(ownship_altitude) + float(ownship_position[2])
    entities = []
    for kind, entity_id, row in zip(kinds, entity_ids, rows):
        position = np.asarray(ownship_position, dtype=np.float64) + row[:3] * PREDICTION_OFFSET_SCALE
        speed_scale = MISSILE_SPEED_DECODE if "missile" in kind else AIR_SPEED_DECODE
        velocity = row[3:6] * speed_scale
        confidence = clip(0.5 * (float(row[6]) + 1.0), 0.0, 1.0)
        if kind == "ownship":
            altitude = float(-position[2]) + bias
            energy = specific_energy(position, velocity, altitude=altitude)
        else:
            energy = max(0.0, specific_energy(position, velocity))
        entities.append(PredictedEntity(entity_id, kind, position, velocity, confidence, energy))
    enemy_energy = sum(entity.energy for entity in entities if entity.kind == "enemy")
    missile_energy = sum(entity.energy for entity in entities if entity.kind == "enemy_missile")
    mean_confidence = float(np.mean([entity.confidence for entity in entities])) if entities else 0.0
    return StatePrediction(
        horizon_s=horizon_s,
        entities=tuple(entities),
        enemy_energy_total=float(enemy_energy),
        enemy_missile_energy_total=float(missile_energy),
        mean_confidence=mean_confidence,
    )


def encode_prediction_target(prediction: StatePrediction, ownship_position: np.ndarray) -> np.ndarray:
    rows = []
    for entity in prediction.entities:
        speed_scale = MISSILE_SPEED_DECODE if "missile" in entity.kind else AIR_SPEED_DECODE
        offset = (entity.position - np.asarray(ownship_position, dtype=np.float64)) / PREDICTION_OFFSET_SCALE
        velocity = entity.velocity / speed_scale
        conf = float(entity.confidence) * 2.0 - 1.0
        rows.append(np.concatenate([np.clip(offset, -1.0, 1.0), np.clip(velocity, -1.0, 1.0), [conf]]))
    if not rows:
        return np.zeros((0, PREDICTION_ENTITY_DIM), dtype=np.float64)
    return np.stack(rows)


def decode_danger(raw: np.ndarray, aggressiveness: float) -> DangerOutput:
    value = float(np.asarray(raw, dtype=np.float64).reshape(-1)[0])
    return DangerOutput(clip(0.5 * (value + 1.0), 0.0, 1.0), clip(aggressiveness, -1.0, 1.0))


def encode_danger_target(danger: DangerOutput) -> np.ndarray:
    return np.array([float(danger.danger_index) * 2.0 - 1.0], dtype=np.float64)


def _unit_or_zero(vector: np.ndarray) -> np.ndarray:
    if norm(vector) < 1e-8:
        return np.zeros(3, dtype=np.float64)
    return unit(vector)


def _shaped(raw: np.ndarray, size: int, name: str) -> np.ndarray:
    array = np.asarray(raw, dtype=np.float64).reshape(-1)
    if array.shape != (size,):
        raise ValueError(f"{name} 出力の長さは {size} である必要があります（実際は {array.shape[0]}）")
    return array


# --- learned/models.py ---

"""推論専用の学習クラス。契約出力をネットが直接出す。学習ループは training/ 側。"""


import numpy as np
import torch



def _tensor(value: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(value), dtype=torch.float32)


def _numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().astype(np.float64)


class _LearnedComponent:
    def state_dict(self) -> dict:
        return self.net.state_dict()

    def load_state_dict(self, blob) -> None:
        self.net.load_state_dict(blob)

    def parameters(self):
        return list(self.net.parameters())

    def eval(self):
        self.net.eval()
        return self

    def train(self, mode: bool = True):
        self.net.train(mode)
        return self


class LearnedStatePredictor(_LearnedComponent, StatePredictor):
    """1 秒先の運動をネットが直接予測する。"""

    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()
        self.net = EntityResidualNet(history_dim(), LOCAL_DIM)

    def predict(self, history, command=None):
        latest = history.latest
        horizon = self.config.prediction_horizon_s
        placeholders = _prediction_placeholders(latest)
        if not placeholders:
            empty = StatePrediction(horizon, (), 0.0, 0.0, 0.0)
            return _condition_prediction(empty, latest, command, horizon)
        local = np.stack([
            entity_local(kind, position, velocity, latest.ownship)
            for kind, _entity_id, position, velocity in placeholders
        ])
        with torch.no_grad():
            raw = _numpy(self.net(_tensor(encode_history(history)), _tensor(local)))
        kinds = tuple(item[0] for item in placeholders)
        ids = tuple(item[1] for item in placeholders)
        prediction = decode_prediction(
            raw,
            kinds,
            ids,
            latest.ownship.position,
            latest.ownship.altitude,
            horizon,
        )
        return _condition_prediction(prediction, latest, command, horizon)


class LearnedDangerIndexModel(_LearnedComponent, DangerIndexModel):
    """agressiveness ごとの被弾期待をネットが直接出す。"""

    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()
        super().__init__(np.asarray(self.config.aggressiveness_grid, dtype=np.float64))
        self.net = DangerNet(LOCAL_DIM, scalar_dim=DANGER_SCALAR_DIM, flat_dim=danger_feature_dim())

    def evaluate(self, observation, prediction, threat, aggressiveness_scalar: float) -> DangerOutput:
        tokens, mask = build_entity_tokens(observation)
        scalars = danger_scalars(prediction, threat, aggressiveness_scalar, observation)
        flat = danger_features(_history_of(observation), prediction, threat, aggressiveness_scalar)
        with torch.no_grad():
            raw = _numpy(
                self.net(
                    features=_tensor(flat),
                    tokens=_tensor(tokens) if tokens.size else None,
                    mask=torch.as_tensor(mask) if mask.size else None,
                    scalars=_tensor(scalars),
                )
            )
        return decode_danger(raw, aggressiveness_scalar)

    def evaluate_batch(
        self,
        observation,
        prediction,
        threat,
        scalars: np.ndarray | None = None,
    ) -> tuple[DangerOutput, ...]:
        """agressiveness のグリッドはトークンを共有し、1 回の順伝播で出す。"""
        chosen = self.aggressiveness_grid if scalars is None else np.asarray(scalars, dtype=np.float64).reshape(-1)
        if chosen.size == 0:
            return ()
        tokens, mask = build_entity_tokens(observation)
        scalar_rows = np.stack([
            danger_scalars(prediction, threat, float(value), observation) for value in chosen
        ])
        flat_rows = np.stack([
            danger_features(_history_of(observation), prediction, threat, float(value))
            for value in chosen
        ])
        with torch.no_grad():
            raw = _numpy(
                self.net(
                    features=_tensor(flat_rows),
                    tokens=_tensor(tokens) if tokens.size else None,
                    mask=torch.as_tensor(mask) if mask.size else None,
                    scalars=_tensor(scalar_rows),
                )
            )
        values = np.asarray(raw, dtype=np.float64).reshape(int(chosen.size), -1)
        return tuple(
            decode_danger(values[index], float(chosen[index])) for index in range(int(chosen.size))
        )


def _protocol_stage_from_env() -> int:
    """段階 1 は離散スナップ。MYAGENT_PROTOCOL_STAGE>=2 で連続値をそのまま出す。"""
    raw = os.environ.get("MYAGENT_PROTOCOL_STAGE", "1")
    try:
        return 2 if int(raw) >= 2 else 1
    except ValueError:
        return 1


class LearnedMacroAgent(_LearnedComponent, MacroAgent):
    """戦術 command と通信をネットが直接出す。"""

    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()
        self.protocol_stage = _protocol_stage_from_env()
        grid = len(self.config.aggressiveness_grid)
        self.net = MacroNet(macro_feature_dim(grid), MACRO_OUTPUT_DIM, COMM_DIM, entity_token_dim=LOCAL_DIM)
        self._intent = "ADVANCE"

    @property
    def last_intent(self) -> str:
        return self._intent

    def reset(self) -> None:
        self._intent = "ADVANCE"

    def act(self, history, prediction, threat, weapon_count, danger_batch, ally_comms, feedback):
        features = macro_features(
            history, prediction, threat, weapon_count, danger_batch, feedback, self.aggressiveness_grid
        )
        if ally_comms:
            comms = np.stack([comm.values for comm in ally_comms])
        else:
            comms = np.zeros((0, COMM_DIM), dtype=np.float64)
        tokens, mask = build_entity_tokens(history.latest)
        with torch.no_grad():
            raw = _numpy(
                self.net(
                    _tensor(features),
                    _tensor(comms),
                    entities=_tensor(tokens) if tokens.size else None,
                    entity_mask=torch.as_tensor(mask) if mask.size else None,
                )
            )
        output = decode_macro(
            raw, history.latest.ownship.entity_id, history.latest.ownship.position, self.protocol_stage
        )
        self._intent = _intent_label(history, threat, output.command.aggressiveness_scalar)
        return output

    @property
    def aggressiveness_grid(self) -> np.ndarray:
        return np.asarray(self.config.aggressiveness_grid, dtype=np.float64)


class LearnedMicroAgent(_LearnedComponent, MicroAgent):
    """フライ・バイ・ワイヤ。許可のない発射は出さない。"""

    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()
        self.net = MicroNet(micro_feature_dim(), MICRO_OUTPUT_DIM, step_dim())
        self._history: ObservationHistory | None = None

    def act(self, observation, prediction, danger, command):
        features = micro_features(observation, prediction, danger, command)
        with torch.no_grad():
            raw = _numpy(self.net(_tensor(features)))
        target_id = match_command_target(observation, command.target_enemy)
        return decode_micro(raw, command.weapon_permit, target_id)

    def set_history(self, history: ObservationHistory | None) -> None:
        self._history = history

    def build_feedback(self, observation, danger: DangerOutput) -> FeedbackVector:
        own = observation.ownship
        initial = max(own.initial_missiles, 1)
        weapon_state = np.array(
            [
                clip(own.remaining_missiles / initial, 0.0, 1.0),
                1.0 if own.launchable else 0.0,
                clip(own.flying_missiles / max(self.config.n_msl_simul, 1), 0.0, 1.0),
                1.0 if own.remaining_missiles > 0 else 0.0,
            ],
            dtype=np.float64,
        )
        energy = specific_energy(own.position, own.velocity, own.altitude)
        return FeedbackVector(danger.danger_index, weapon_state, clip(energy / ENERGY_SCALE, 0.0, 3.0))


class LearnedCentralizedCritic(_LearnedComponent, CentralizedCritic):
    """訓練時の俯瞰価値。推論戦闘ステップからは通常呼ばない。"""

    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()
        self.net = CriticNet(critic_aircraft_dim())

    def evaluate(self, histories, predictions, threats, weapon_counts, truth=None) -> float:
        with torch.no_grad():
            rows, mask = critic_agent_rows(histories, predictions, threats, weapon_counts)
            flat = critic_features(histories, predictions, threats, weapon_counts, truth)
            value = self.net(
                features=_tensor(flat),
                agent_rows=_tensor(rows) if rows.size else None,
                agent_mask=torch.as_tensor(mask) if mask.size else None,
            )
            return float(value.item())


class LearnedSubstitute:
    """学習で差し替える 5 枠。残弾と衝突予測はパイプライン側のルールベース。"""

    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()
        self.predictor = LearnedStatePredictor(self.config)
        self.danger_model = LearnedDangerIndexModel(self.config)
        self.macro = LearnedMacroAgent(self.config)
        self.micro = LearnedMicroAgent(self.config)
        self.critic = LearnedCentralizedCritic(self.config)
        self.policy_std = {}

    @property
    def components(self):
        return (self.predictor, self.danger_model, self.macro, self.micro, self.critic)

    def parameters(self):
        tensors = []
        for component in self.components:
            tensors.extend(component.parameters())
        return tensors

    def state_dict(self) -> dict:
        return {
            "predictor": self.predictor.state_dict(),
            "danger_model": self.danger_model.state_dict(),
            "macro": self.macro.state_dict(),
            "micro": self.micro.state_dict(),
            "critic": self.critic.state_dict(),
        }

    def load_state_dict(self, blob: dict) -> None:
        for name in ("predictor", "danger_model", "macro", "micro", "critic"):
            _load_matching_state(getattr(self, name).net, blob.get(name))

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str) -> None:
        blob = _torch_load(path)
        if isinstance(blob, dict) and "state_dict" in blob and "predictor" not in blob:
            self.policy_std = dict(blob.get("policy_std") or {})
            blob = blob["state_dict"]
        self.load_state_dict(blob)

    def eval(self):
        for component in self.components:
            component.eval()
        return self

    def to(self, device):
        for component in self.components:
            component.net.to(device)
        return self


def _prediction_placeholders(latest: StepObservation):
    rows = []
    own = latest.ownship
    rows.append(("ownship", own.entity_id, own.position, own.velocity))
    for ally in latest.allies:
        rows.append(("ally", ally.entity_id, ally.position, ally.velocity))
    for enemy in latest.enemies:
        rows.append(("enemy", enemy.entity_id, enemy.position, enemy.velocity))
    for missile in latest.enemy_missiles:
        rows.append(("enemy_missile", missile.entity_id, missile.position, missile.velocity))
    for missile in latest.friend_missiles:
        rows.append(("friend_missile", missile.entity_id, missile.position, missile.velocity))
    return rows


def _history_of(observation):
    return ObservationHistory((observation,))


def _intent_label(history, threat, aggressiveness: float) -> str:
    if not history.latest.enemies:
        return "ADVANCE"
    if aggressiveness <= -0.25:
        return "EVADE" if threat.threat_index >= 0.45 else "WITHDRAW"
    return "APPROACH"


def _load_matching_state(module, blob) -> None:
    """形が一致する重みだけ載せる。ミクロ入力を変えても危険度のチェックポイントは残る。"""
    if not isinstance(blob, dict):
        return
    current = module.state_dict()
    filtered = {}
    for key, value in blob.items():
        if key not in current:
            continue
        if tuple(getattr(value, "shape", ())) != tuple(current[key].shape):
            continue
        filtered[key] = value
    module.load_state_dict(filtered, strict=False)


def _torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


# --- pipeline.py ---

"""6 つのモデルと feedback を、戦闘 1 ステップの順でつなぐ。"""


from dataclasses import dataclass

import numpy as np



@dataclass(eq=False)
class PipelineStep:
    history: ObservationHistory
    ally_comms: tuple[CommunicationVector, ...]
    weapon_count: WeaponCountOutput
    prediction: StatePrediction
    threat: ThreatOutput
    danger_batch: tuple[DangerOutput, ...]
    feedback_in: FeedbackVector
    macro: MacroOutput
    danger: DangerOutput
    action: MicroAction
    feedback_out: FeedbackVector


class TacticalPipeline:
    """分散実行の 1 機分。コンポーネントは同名の引数で学習実装へ差し替えられる。"""

    def __init__(
        self,
        weapon_counter: EnemyWeaponCounter,
        predictor: StatePredictor,
        threat_model: StaticThreatModel,
        danger_model: DangerIndexModel,
        macro: MacroAgent,
        micro: MicroAgent,
        critic: CentralizedCritic,
    ):
        self.weapon_counter = weapon_counter
        self.predictor = predictor
        self.threat_model = threat_model
        self.danger_model = danger_model
        self.macro = macro
        self.micro = micro
        self.critic = critic
        self._previous_weapon: WeaponCountOutput | None = None
        self._feedback = FeedbackVector.zeros()

    def reset(self) -> None:
        for component in (
            self.weapon_counter,
            self.predictor,
            self.threat_model,
            self.danger_model,
            self.macro,
            self.micro,
            self.critic,
        ):
            component.reset()
        self._previous_weapon = None
        self._feedback = FeedbackVector.zeros()

    def step(
        self,
        history: ObservationHistory,
        ally_comms: tuple[CommunicationVector, ...] = (),
    ) -> PipelineStep:
        ally_comms = tuple(ally_comms)
        check_ally_comms(ally_comms)
        observation = history.latest

        weapon_count = self.weapon_counter.step(history, self._previous_weapon)
        check_weapon_count(weapon_count, observation)

        prediction = self.predictor.predict(history)
        check_prediction(prediction)

        threat = self.threat_model.evaluate(observation, prediction)
        check_threat(threat)

        danger_batch = self.danger_model.evaluate_batch(observation, prediction, threat)
        if len(danger_batch) != len(self.danger_model.aggressiveness_grid):
            raise RuntimeError("危険度バッチの長さが agressiveness のグリッドと一致しません")
        for danger in danger_batch:
            check_danger(danger)

        macro = self.macro.act(
            history,
            prediction,
            threat,
            weapon_count,
            danger_batch,
            ally_comms,
            self._feedback,
        )
        check_macro(macro)

        danger = self.danger_model.evaluate(
            observation,
            prediction,
            threat,
            macro.command.aggressiveness_scalar,
        )
        check_danger(danger)

        if hasattr(self.micro, "set_history"):
            self.micro.set_history(history)
        action = self.micro.act(observation, prediction, danger, macro.command)
        check_micro(action)
        if action.launch and macro.command.weapon_permit[0] <= 0.5:
            raise RuntimeError("ミクロが weapon_permit のない発射を出力しました")

        feedback_out = self.micro.build_feedback(observation, danger)
        check_feedback(feedback_out)

        result = PipelineStep(
            history=history,
            ally_comms=ally_comms,
            weapon_count=weapon_count,
            prediction=prediction,
            threat=threat,
            danger_batch=danger_batch,
            feedback_in=self._feedback,
            macro=macro,
            danger=danger,
            action=action,
            feedback_out=feedback_out,
        )
        self._previous_weapon = weapon_count
        self._feedback = feedback_out
        return result

    def centralized_value(
        self,
        steps: tuple[PipelineStep, ...] | list[PipelineStep],
        truth: dict | None = None,
    ) -> float:
        """訓練用クリティック。戦闘中の step からは呼ばない。"""
        steps = tuple(steps)
        value = self.critic.evaluate(
            tuple(step.history for step in steps),
            tuple(step.prediction for step in steps),
            tuple(step.threat for step in steps),
            tuple(step.weapon_count for step in steps),
            truth,
        )
        if not np.isfinite(value):
            raise RuntimeError("セントラルクリティックの出力が有限でありません")
        return float(value)


def build_pipeline(config: RuleBasedConfig | None = None, **components) -> TacticalPipeline:
    """未指定の枠にはルールベース実装を入れる。

    差し替え例: build_pipeline(macro=LearnedMacroAgent(config))
    """
    config = config or RuleBasedConfig()
    return TacticalPipeline(
        weapon_counter=components.get("weapon_counter") or RuleBasedEnemyWeaponCounter(config),
        predictor=components.get("predictor") or RuleBasedStatePredictor(config),
        threat_model=components.get("threat_model") or RuleBasedStaticThreatModel(config),
        danger_model=components.get("danger_model") or RuleBasedDangerIndexModel(config),
        macro=components.get("macro") or RuleBasedMacroAgent(config),
        micro=components.get("micro") or RuleBasedMicroAgent(config),
        critic=components.get("critic") or RuleBasedCentralizedCritic(config),
    )


def build_rule_based_pipeline(config: RuleBasedConfig | None = None) -> TacticalPipeline:
    return build_pipeline(config)


def config_for_doctrine(name: str, base: RuleBasedConfig | None = None) -> RuleBasedConfig:
    """名前付きドクトリンの閾値と編隊パラメータを載せた設定。未知なら従来設定のまま。"""
    base = base or RuleBasedConfig()
    from Agents.MyAgent.doctrines import config_overrides

    overrides = config_overrides(name)
    if not overrides:
        return base
    return replace(base, **overrides)


# --- learned/__init__.py ---

"""ルールベースの代わりに差し替える学習クラス。

残弾カウントと衝突予測は数式のまま、パイプラインの既定実装を使う。
状態予測、危険度、マクロ、ミクロ、集中クリティックをここから渡す。

    pipeline = build_learned_pipeline()

マクロとミクロはルールへ線形混合しない。戦闘でも訓練でも学習ネットの出力をそのまま使う。
"""



__all__ = [
    "LearnedCentralizedCritic",
    "LearnedDangerIndexModel",
    "LearnedMacroAgent",
    "LearnedMicroAgent",
    "LearnedStatePredictor",
    "LearnedSubstitute",
    "build_learned_pipeline",
]


# 戦闘の step が実際に呼ぶ学習枠。集中クリティックは訓練用で、ここには含めない。
ACTION_LEARNED_MODULES = ("predictor", "danger_model", "macro", "micro")


def parse_learned_module_list(raw: str) -> frozenset[str]:
    allowed = set(ACTION_LEARNED_MODULES)
    return frozenset(part.strip() for part in str(raw).split(",") if part.strip() in allowed)


DEFAULT_LEARNED_MODULES = frozenset(("danger_model",))


def resolve_learned_spec(
    team: str,
    configured_checkpoint: str,
    use_learned: bool,
    configured_modules: frozenset[str] | None = None,
) -> tuple[frozenset[str], str] | None:
    """この機が載せる学習枠とチェックポイント。None なら全部ルールベース。

    チーム別の環境変数があればそちらを優先する。同じプロセスで
    Red と Blue に別の差し替えを載せるため。
    """
    team_key = str(team or "").strip().upper()
    side = f"MYAGENT_{team_key}_" if team_key in ("RED", "BLUE") else ""
    if side and os.environ.get(side + "FORCE_RULE"):
        return None
    side_selected = bool(side) and (
        side + "LEARNED_MODULES" in os.environ or side + "CHECKPOINT" in os.environ
    )
    if not side_selected and os.environ.get("MYAGENT_FORCE_RULE"):
        return None
    # None は未指定（危険度だけ）。空集合は明示的に全枠ルール。
    fallback_modules = DEFAULT_LEARNED_MODULES if configured_modules is None else configured_modules
    if side_selected:
        if side + "LEARNED_MODULES" in os.environ:
            names = parse_learned_module_list(os.environ.get(side + "LEARNED_MODULES", ""))
        else:
            # チーム別チェックポイントだけ指定された場合も、全枠ではなく危険度のみ。
            names = frozenset(fallback_modules)
        if side + "CHECKPOINT" in os.environ:
            checkpoint = os.environ.get(side + "CHECKPOINT", "")
        else:
            checkpoint = os.environ.get("MYAGENT_CHECKPOINT") or configured_checkpoint
        if not names or not checkpoint:
            return None
        return names, checkpoint
    if not use_learned:
        return None
    if "MYAGENT_LEARNED_MODULES" in os.environ:
        names = parse_learned_module_list(os.environ.get("MYAGENT_LEARNED_MODULES", ""))
        if not names:
            return None
    else:
        # configured_modules が None のときだけ危険度枠。空集合は全枠ルール。
        names = frozenset(fallback_modules)
    checkpoint = os.environ.get("MYAGENT_CHECKPOINT") or configured_checkpoint
    if not names or not checkpoint:
        return None
    return names, checkpoint



def build_selective_learned_pipeline(config: RuleBasedConfig, names: frozenset[str], checkpoint: str):
    """names に入った枠だけチェックポイントの学習実装にし、残りはルールベースにする。

    記録時と戦闘時で方策を変えない。学習枠はルールとの線形補間をせず、そのネットだけを使う。
    """
    substitute = LearnedSubstitute(config)
    if checkpoint:
        try:
            substitute.load(checkpoint)
        except Exception:
            pass
    substitute.eval()
    rule_builders = {
        "predictor": RuleBasedStatePredictor,
        "danger_model": RuleBasedDangerIndexModel,
        "macro": RuleBasedMacroAgent,
        "micro": RuleBasedMicroAgent,
    }
    selected = {}
    for name, rule_builder in rule_builders.items():
        if name in names:
            selected[name] = getattr(substitute, name)
        else:
            selected[name] = rule_builder(config)
    return build_pipeline(config, **selected), dict(substitute.policy_std or {})


def build_learned_pipeline(config: RuleBasedConfig | None = None, substitute: LearnedSubstitute | None = None, **overrides):
    """未指定の学習枠には LearnedSubstitute を入れる。残弾と衝突予測はルールベース。"""

    if substitute is not None:
        config = substitute.config
    else:
        config = config or RuleBasedConfig()
        substitute = LearnedSubstitute(config)
    return build_pipeline(
        config,
        weapon_counter=overrides.get("weapon_counter"),
        predictor=overrides.get("predictor") or substitute.predictor,
        threat_model=overrides.get("threat_model"),
        danger_model=overrides.get("danger_model") or substitute.danger_model,
        macro=overrides.get("macro") or substitute.macro,
        micro=overrides.get("micro") or substitute.micro,
        critic=overrides.get("critic") or substitute.critic,
    )


# --- agent.py ---

"""シミュレータの 1 機エージェント。戦闘ステップの中で階層パイプラインを回す。"""






_TRACE_LAST_TIME = None
_TRACE_MAX_BYTES = 8 * 1024 * 1024


def _coerce_seconds(value) -> float | None:
    """Time 型を float() すると 0 になることがあるので、数値と文字列の両方を見る。"""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        number = None
        for name in ("total_seconds", "to_seconds", "seconds", "getSeconds"):
            method = getattr(value, name, None)
            if not callable(method):
                continue
            try:
                number = float(method())
                break
            except Exception:
                number = None
        if number is None:
            text = str(value).strip().replace("[s]", "").replace("s", "")
            try:
                number = float(text.split()[0])
            except (TypeError, ValueError, IndexError):
                return None
    if number != number or abs(number) == float("inf"):
        return None
    return number


def _track_id(track, fallback: str) -> str:
    truth = getattr(track, "truth", None)
    if callable(truth):
        try:
            truth = truth()
        except Exception:
            return fallback
    if truth is None or str(truth) in {"", "None"}:
        return fallback
    return str(truth)


def _callable_vector(obj, method_name: str) -> np.ndarray | None:
    method = getattr(obj, method_name, None)
    if not callable(method):
        return None
    try:
        return np.asarray(method(), dtype=np.float64).reshape(3)
    except Exception:
        return None


class HierarchicalRuleAgent(SingleAssetAgent):
    """各機に載る分散実行エージェント。

    マクロとミクロは今はルールベース実装で、パイプラインの引数を
    学習済みクラスへ替えると同じデータフローのまま差し替えられる。
    シミュレータへの操縦指令は、初期ルールベースと同じ目標方位・目標速度
    （fromDirAndVel）に変換する。pitch / yaw / roll / accel 自体も毎ステップ計算する。
    """

    def initialize(self):
        super().initialize()
        self._pending = None
        self._launch_pending = False
        self._tracks = {}
        self._history = deque(maxlen=MAX_HISTORY)
        self._team_forward = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self._d_line = None
        self._d_out = None
        self._local_motion = None
        self._parent_motion = None
        self._minimum_v = 200.0
        self._recovery_dst_v = 250.0
        self._command_mode = "fromDirAndVel"
        if getattr(self, "isDummy", False):
            return
        self._rule_config = self._read_config()
        self._pipeline = self._build_runtime_pipeline()

    def serializeInternalState(self, archive, full: bool):
        super().serializeInternalState(archive, full)

    def validate(self):
        super().validate()
        if getattr(self, "isDummy", False) or not hasattr(self, "_pipeline"):
            return
        self._history.clear()
        self._tracks = {}
        self._pending = None
        self._launch_pending = False
        self._sim_seconds = 0.0
        self._sim_started = False
        self._reward_command = None
        # initialize 時点では team が空のことがある。validate で再解決し、
        # MYAGENT_{TEAM}_LEARNED_MODULES を拾って explore 用の .net を載せる。
        try:
            self._rule_config = self._read_config()
            self._pipeline = self._build_runtime_pipeline()
        except Exception:
            pass
        self._pipeline.reset()
        try:
            if float(self.manager.getTime()) < 1.0:
                COMM_BUS.reset()
        except Exception:
            COMM_BUS.reset()
        self._read_team_geometry()
        self._set_flight_mode()

    def observation_space(self):
        return spaces.Discrete(1)

    def action_space(self):
        return spaces.Discrete(1)

    def makeObs(self):
        return 1

    def deploy(self, action):
        del action
        if getattr(self, "isDummy", False) or not hasattr(self, "_pipeline"):
            return
        if not self._alive():
            self._mark_training_dead()
            return
        observation = self._observe()
        self._history.append(observation)
        team = str(self.getTeam())
        COMM_BUS.begin_step(observation.time)
        comms = COMM_BUS.read(team, observation.ownship.entity_id)
        history = ObservationHistory(tuple(self._history))
        result = self._pipeline.step(history, comms)
        result, train_events = self._explore_for_training(history, result)
        self._apply_opening_aggressiveness(observation, result, train_events)
        self._commit_feedback(observation, result)
        COMM_BUS.publish(team, result.macro.communication)
        self._pending = result
        self._launch_pending = bool(result.action.launch)
        self._trace(observation, result)
        self._record_training_step(history, result, train_events)

    def control(self):
        if getattr(self, "_pending", None) is None or not self._alive():
            return
        self._write_commands(self._pending, launch=bool(self._launch_pending))
        self._launch_pending = False

    def convertActionFromAnother(self, decision, command):
        del decision, command
        return 1

    def controlWithAnotherAgent(self, decision, command):
        del decision, command
        self.control()

    def _read_config(self) -> RuleBasedConfig:
        config = RuleBasedConfig(
            k_shoot=float(self._number("kShoot", 0.25)),
            k_break=float(self._number("kBreak", 0.2)),
            n_msl_simul=max(1, int(self._number("nMslSimul", 1))),
            theta_evasion_deg=float(self._number("thetaEvasion", -45.0)),
            theta_normal_deg=float(self._number("thetaNormal", 10.0)),
            theta_withdraw_deg=float(self._number("thetaWithdraw", 15.0)),
            cmd_delta_az_deg=float(self._number("cmdDeltaAzLimit", 45.0)),
            h_evasion=float(self._number("hEvasion", 4000.0)),
            h_normal=float(self._number("hNormal", 12000.0)),
            minimum_v=float(self._number("minimumV", 200.0)),
            nominal_throttle=float(self._number("nominalThrottle", 1.0)),
        )
        self._minimum_v = config.minimum_v
        self._recovery_dst_v = float(self._number("minimumRecoveryDstV", 250.0))
        mode = str(self._number("flightCommandMode", "fromDirAndVel"))
        self._command_mode = "direct" if mode == "direct" else "fromDirAndVel"
        self._trace_enabled = bool(self._number("traceDecisions", False))
        self._record_training = bool(self._number("recordTraining", False)) or bool(
            os.environ.get("MYAGENT_RECORD", "")
        )
        team_key = self._runtime_team().strip().upper()
        team_checkpoint = ""
        team_force_rule = False
        if team_key in ("RED", "BLUE"):
            team_checkpoint = str(os.environ.get(f"MYAGENT_{team_key}_CHECKPOINT", "") or "")
            team_force_rule = bool(os.environ.get(f"MYAGENT_{team_key}_FORCE_RULE", ""))
        self._learned_checkpoint = str(
            team_checkpoint
            or os.environ.get("MYAGENT_CHECKPOINT")
            or self._number("learnedCheckpoint", "")
            or ""
        )
        force_rule = bool(os.environ.get("MYAGENT_FORCE_RULE", "")) or team_force_rule
        self._use_learned = (not force_rule) and (
            bool(self._number("useLearnedPipeline", False)) or bool(self._learned_checkpoint)
        )
        raw_modules = str(self._number("learnedModules", "") or "").strip()
        if raw_modules.lower() in {"none", "rule"}:
            # 入力幅を変えた危険度ネットは、再学習するまで載せない。
            self._learned_modules = frozenset()
        else:
            configured_modules = parse_learned_module_list(raw_modules)
            self._learned_modules = configured_modules or frozenset(DEFAULT_LEARNED_MODULES)
        doctrine = self._configured_doctrine()
        if doctrine:
            config = config_for_doctrine(doctrine, config)
            if not config.doctrine:
                print(f"MyAgent unknown doctrine={doctrine}", flush=True)
        return config

    def _configured_doctrine(self) -> str:
        """チーム別の環境変数、共通の環境変数、モデル設定の順でドクトリン名を読む。"""
        team = self._runtime_team().strip().upper()
        keys = []
        if team:
            keys.append(f"MYAGENT_{team}_DOCTRINE")
        keys.append("MYAGENT_DOCTRINE")
        for key in keys:
            value = str(os.environ.get(key, "") or "").strip()
            if value:
                return value
        try:
            raw = self.modelConfig
            if isinstance(raw, dict):
                return str(raw.get("doctrine", "") or "").strip()
        except Exception:
            return ""
        return ""

    def _runtime_team(self) -> str:
        try:
            team = str(self.getTeam())
            if team:
                return team
        except Exception:
            pass
        try:
            full = str(self.parent.getFullName())
        except Exception:
            full = ""
        if full.startswith("Red"):
            return "Red"
        if full.startswith("Blue"):
            return "Blue"
        return ""

    def _build_runtime_pipeline(self):
        """通常はルール。チェックポイントがあれば学習パイプラインを載せる。

        MYAGENT_RED_LEARNED_MODULES のようにチームを指定すると、その枠だけを学習済みにする。
        """
        spec = resolve_learned_spec(
            self._runtime_team(),
            configured_checkpoint=str(getattr(self, "_learned_checkpoint", "") or ""),
            use_learned=bool(getattr(self, "_use_learned", False)),
            configured_modules=getattr(self, "_learned_modules", None),
        )
        self._acting_as_rule = spec is None
        if spec is None:
            if os.environ.get("MYAGENT_COMPARE"):
                print(f"MyAgent team={self._runtime_team() or '?'} learned=rule", flush=True)
            return build_rule_based_pipeline(self._rule_config)
        names, checkpoint = spec
        pipeline, self._policy_std = build_selective_learned_pipeline(self._rule_config, names, checkpoint)
        if os.environ.get("MYAGENT_COMPARE"):
            print(
                f"MyAgent team={self._runtime_team() or '?'} learned={','.join(sorted(names))}",
                flush=True,
            )
        return pipeline

    def _mark_training_dead(self) -> None:
        if not getattr(self, "_record_training", False):
            return
        try:
            from Agents.MyAgent.training.runtime_sink import try_mark_dead

            try_mark_dead(str(self.parent.getFullName()))
        except Exception:
            return

    def _apply_opening_aggressiveness(self, observation, result, train_events) -> None:
        """戦術シナリオの開始直後だけ、指定した agressiveness で飛ばす。"""
        try:
            from Agents.MyAgent.training.tactical_init import opening_aggressiveness
        except Exception:
            return
        value = opening_aggressiveness(float(observation.time), observation.ownship.team)
        if value is None:
            return
        result.macro.command.aggressiveness_scalar = value
        values = result.macro.communication.values
        if len(values) > 3:
            values[3] = value
        try:
            result.danger = self._pipeline.danger_model.evaluate(
                observation,
                result.prediction,
                result.threat,
                value,
            )
            result.action = self._pipeline.micro.act(
                observation, result.prediction, result.danger, result.macro.command
            )
        except Exception:
            return
        if isinstance(train_events, dict):
            train_events["tactical_aggressiveness"] = value

    def _explore_for_training(self, history, result):
        if not getattr(self, "_record_training", False) or not getattr(self, "_use_learned", False):
            return result, {}
        try:
            from Agents.MyAgent.training.explore import explore_step

            return explore_step(self._pipeline, history, result, getattr(self, "_policy_std", None))
        except Exception:
            return result, {}

    def _micro_step_reward(self, history, result) -> float:
        import os

        from Agents.MyAgent.training.rewards import MicroRewardInputs, micro_reward

        phase = os.environ.get("MYAGENT_PHASE", "")
        phase_number = 4
        for number, prefix in ((1, "p1"), (2, "p2"), (3, "p3"), (4, "p4")):
            if phase.startswith(prefix):
                phase_number = number
                break
        observation = history.latest
        command = getattr(self, "_reward_command", None)
        self._reward_command = result.macro.command
        if command is None:
            return 0.0
        offset = command.target_pose[:3] - observation.ownship.position
        distance = float(np.linalg.norm(offset))
        forward = observation.ownship.forward / max(float(np.linalg.norm(observation.ownship.forward)), 1e-6)
        heading = float(np.arccos(np.clip(np.dot(forward, offset / max(distance, 1e-6)), -1.0, 1.0)))
        speed_err = float(np.linalg.norm(command.target_pose[3:6]) - observation.ownship.speed)
        terms = micro_reward(
            phase_number,
            MicroRewardInputs(
                distance_m=distance,
                heading_error_rad=heading,
                speed_error_mps=speed_err,
                specific_energy=specific_energy(
                    observation.ownship.position,
                    observation.ownship.velocity,
                    observation.ownship.altitude,
                ),
                aggressiveness=float(command.aggressiveness_scalar),
            ),
        )
        return float(terms["total"])

    def _record_training_step(self, history, result, train_events=None) -> None:
        if not getattr(self, "_record_training", False):
            return
        try:
            from Agents.MyAgent.training.bc import attach_bc_features
            from Agents.MyAgent.training.runtime_sink import try_record_step

            features = attach_bc_features(history, result, result.ally_comms)
            events = dict(train_events or {})
            events.setdefault("reward", self._micro_step_reward(history, result))
            truth_ids = events.get("truth_enemy_ids")
            if truth_ids is not None:
                from Agents.MyAgent.training.rewards import detection_step_reward

                events["detection_reward"] = detection_step_reward(
                    [enemy.entity_id for enemy in history.latest.enemies],
                    truth_ids,
                    events.get("ally_detected", ()),
                )
            events.setdefault("team_reward", 0.0)
            doctrine = str(getattr(self._rule_config, "doctrine", "") or "")
            events["doctrine"] = doctrine or "baseline"
            events["intent"] = str(getattr(self._pipeline.macro, "last_intent", ""))
            events["viewpoint"] = "tactic" if getattr(self, "_acting_as_rule", True) else "counter"
            # ルール側は自分の出力を教師にする。相手側の学習ステップは対処の見本になる。
            teacher = result if getattr(self, "_acting_as_rule", True) else None
            try_record_step(result, teacher=teacher, features=features, events=events)
        except Exception:
            return

    def _external_elapsed(self, step: float) -> float | None:
        for reader in (
            lambda: self.manager.getElapsedTime(),
            lambda: self.manager.getTime(),
        ):
            try:
                number = _coerce_seconds(reader())
            except Exception:
                number = None
            if number is not None and number > 0.0:
                return number
        for reader in (
            lambda: self.getStepCount(),
            lambda: self.manager.getAgentStepCount(str(self.parent.getFullName())),
        ):
            try:
                count = int(reader())
            except Exception:
                count = 0
            if count > 0:
                return count * step
        return None

    def _elapsed_seconds(self, dt: float) -> float:
        """経過秒。シミュレータ時刻もステップ番号も 0 のままなら、観測回数で進める。"""
        step = float(dt) if dt and float(dt) > 0.0 else 1.0
        previous = float(getattr(self, "_sim_seconds", 0.0))
        external = self._external_elapsed(step)
        if external is not None and external > previous + 1e-4:
            self._sim_seconds = external
            self._sim_started = True
            return external
        if not getattr(self, "_sim_started", False):
            self._sim_started = True
            self._sim_seconds = 0.0
            return 0.0
        self._sim_seconds = previous + step
        return self._sim_seconds

    def _commit_feedback(self, observation, result) -> None:
        """探索や開幕上書きの後の危険度で、次ステップへ渡す feedback を揃える。"""
        micro = getattr(getattr(self, "_pipeline", None), "micro", None)
        if micro is None or not hasattr(micro, "build_feedback"):
            return
        try:
            fresh = micro.build_feedback(observation, result.danger)
        except Exception:
            return
        self._pipeline._feedback = fresh
        result.feedback_out = fresh

    def _number(self, key: str, default):
        try:
            return getValueFromJsonKRD(self.modelConfig, key, self.randomGen, default)
        except Exception:
            return default

    def _trace(self, observation, result) -> None:
        """各モジュールの判断を 1 行ずつ残す。飛行には影響させない。"""
        if not getattr(self, "_trace_enabled", False):
            return
        try:
            aim = np.asarray(result.action.desired_direction, dtype=np.float64)
            horizontal = float(np.hypot(aim[0], aim[1]))
            pitch_deg = float(np.degrees(np.arctan2(-aim[2], max(horizontal, 1e-6))))
            forward = np.asarray(observation.team_forward, dtype=np.float64)
            record = {
                "t": round(float(observation.time), 3),
                "id": observation.ownship.entity_id,
                "intent": getattr(self._pipeline.macro, "last_intent", ""),
                "enemies": len(observation.enemies),
                "missiles": len(observation.enemy_missiles),
                "threat": round(float(result.threat.threat_index), 3),
                "danger": round(float(result.danger.danger_index), 3),
                "aggressiveness": round(float(result.macro.command.aggressiveness_scalar), 3),
                "aim_dot_team_forward": round(float(np.dot(aim[:2], forward[:2])), 3),
                "pitch_deg": round(pitch_deg, 2),
                "launch": bool(result.action.launch),
            }
            path = os.path.join(os.path.dirname(__file__), "..", "decision_trace.jsonl")
            global _TRACE_LAST_TIME
            mode = "a"
            oversized = False
            try:
                oversized = os.path.exists(path) and os.path.getsize(path) > _TRACE_MAX_BYTES
            except OSError:
                oversized = False
            if _TRACE_LAST_TIME is None or record["t"] < _TRACE_LAST_TIME - 0.5 or oversized:
                mode = "w"
            _TRACE_LAST_TIME = record["t"]
            with open(path, mode, encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            return

    def _alive(self) -> bool:
        try:
            return bool(self.parent.isAlive())
        except Exception:
            return False

    def _read_team_geometry(self) -> None:
        try:
            ruler = self.manager.getRuler()()
            observables = ruler.observables
            east = str(observables["eastSider"]())
            if str(self.getTeam()) == east:
                self._team_forward = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            else:
                self._team_forward = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            self._d_line = float(observables["dLine"]())
            self._d_out = float(observables["dOut"]())
        except Exception:
            return

    def _set_flight_mode(self) -> None:
        mode = "direct" if self._command_mode == "direct" else "fromDirAndVel"
        try:
            self.parent.setFlightControllerMode(mode)
        except Exception:
            return

    def _is_enemy_escort(self, entity_id: str) -> bool:
        """航跡が指す機体名から、敵の護衛戦闘機かどうかを分ける。

        レーダ航跡自体に機種は乗らない。truth の機体名に Fighter があれば護衛機、
        Escorted があれば護衛対象機とする。名前が取れない航跡は護衛機枠に入れない。
        """
        try:
            found = self.manager.getAsset(entity_id)
        except Exception:
            return False
        asset = found() if callable(found) else found
        if asset is None:
            return False
        name = ""
        for reader in ("getFullName", "getFactoryModelName", "getName"):
            method = getattr(asset, reader, None)
            if not callable(method):
                continue
            try:
                name = str(method())
            except Exception:
                continue
            if name and name != "None":
                break
        if "Escorted" in name:
            return False
        if "Fighter" in name:
            return True
        try:
            missiles = getattr(asset, "numMsls", None)
            return missiles is not None and int(missiles) > 0
        except Exception:
            return False

    def _observe(self):
        local = self.getLocalCRS()
        parent = self.parent
        observables = parent.observables
        raw_motion = observables["motion"]
        self._parent_motion = MotionState(raw_motion)
        self._local_motion = self._parent_motion.transformTo(local)
        position = np.asarray(self._local_motion.pos(), dtype=np.float64).reshape(3)
        velocity = np.asarray(self._local_motion.vel(), dtype=np.float64).reshape(3)
        angular_velocity = _callable_vector(self._local_motion, "omega")
        forward = _callable_vector_with_argument(self._local_motion, np.array([1.0, 0.0, 0.0]))
        right = _callable_vector_with_argument(self._local_motion, np.array([0.0, 1.0, 0.0]))
        down = _callable_vector_with_argument(self._local_motion, np.array([0.0, 0.0, 1.0]))
        try:
            altitude = float(self._local_motion.getHeight())
        except Exception:
            altitude = float(-position[2])

        weapon = json_get(observables, "weapon", {})
        spec_weapon = json_get(json_get(observables, "spec", {}), "weapon", {})
        flying = 0
        friend_missiles = []
        for missile in json_list(weapon, "missiles"):
            alive = bool(json_get(missile, "isAlive", False))
            launched = bool(json_get(missile, "hasLaunched", False))
            if not (alive and launched):
                continue
            flying += 1
            motion = json_get(missile, "motion", None)
            if motion is None:
                continue
            try:
                missile_motion = MotionState(motion).transformTo(local)
                friend_missiles.append({
                    "id": f"friend-msl-{flying}",
                    "position": np.asarray(missile_motion.pos(), dtype=np.float64).reshape(3),
                    "velocity": np.asarray(missile_motion.vel(), dtype=np.float64).reshape(3),
                    "alive": True,
                })
            except Exception:
                continue

        self._tracks = {}
        enemies = []
        escorts = []
        sensor = json_get(observables, "sensor", {})
        for track in json_list(sensor, "track"):
            try:
                parsed = Track3D(track).transformTo(local)
                entity_id = _track_id(parsed, f"enemy-{len(enemies)}")
                self._tracks[entity_id] = parsed
                record = {
                    "id": entity_id,
                    "position": np.asarray(parsed.pos(), dtype=np.float64).reshape(3),
                    "velocity": np.asarray(parsed.vel(), dtype=np.float64).reshape(3),
                    "alive": True,
                }
                enemies.append(record)
                if self._is_enemy_escort(entity_id):
                    escorts.append(dict(record, escort=True))
            except Exception:
                continue

        enemy_missiles = []
        mws = json_get(sensor, "mws", {})
        for index, track in enumerate(json_list(mws, "track")):
            try:
                parsed = Track2D(track).transformTo(local)
                origin = _callable_vector(parsed, "origin")
                direction = _callable_vector(parsed, "dir")
                rate = _callable_vector(parsed, "omega")
                if direction is None:
                    continue
                enemy_missiles.append({
                    "id": _track_id(parsed, f"mws-{index}"),
                    "observer_position": position if origin is None else origin,
                    "direction": direction,
                    "direction_rate": np.zeros(3) if rate is None else rate,
                    "range_known": False,
                })
            except Exception:
                continue

        allies = []
        shared = json_get(json_get(observables, "shared", {}), "fighter", {})
        my_name = str(parent.getFullName())
        for name, fighter in json_items(shared):
            if str(name) == my_name or not bool(json_get(fighter, "isAlive", False)):
                continue
            motion = json_get(fighter, "motion", None)
            if motion is None:
                continue
            try:
                ally_motion = MotionState(motion).transformTo(local)
                allies.append({
                    "id": str(name),
                    "position": np.asarray(ally_motion.pos(), dtype=np.float64).reshape(3),
                    "velocity": np.asarray(ally_motion.vel(), dtype=np.float64).reshape(3),
                    "alive": True,
                })
            except Exception:
                continue

        try:
            dt = float(self.getStepInterval() * self.manager.getBaseTimeStep())
        except Exception:
            dt = 1.0
        now = self._elapsed_seconds(dt)
        propulsion = json_get(observables, "propulsion", {})
        return parse_step({
            "time": now,
            "dt": dt if dt > 0.0 else 1.0,
            "team_forward": self._team_forward,
            "d_line": self._d_line,
            "d_out": self._d_out,
            "ownship": {
                "id": my_name,
                "team": str(self.getTeam()),
                "position": position,
                "velocity": velocity,
                "forward": forward,
                "right": right,
                "down": down,
                "angular_velocity": np.zeros(3) if angular_velocity is None else angular_velocity,
                "altitude": altitude,
                "remaining_missiles": int(json_get(weapon, "remMsls", 0) or 0),
                "initial_missiles": int(json_get(spec_weapon, "numMsls", 4) or 4),
                "launchable": bool(json_get(weapon, "launchable", False)),
                "flying_missiles": flying,
                "fuel_remaining": float(json_get(propulsion, "fuelRemaining", 0.0) or 0.0),
                "alive": True,
            },
            "allies": allies,
            "enemies": enemies,
            "enemy_escorts": escorts,
            "enemy_missiles": enemy_missiles,
            "friend_missiles": friend_missiles,
        })

    def _write_commands(self, result, launch: bool) -> None:
        name = self.parent.getFullName()
        direction = np.asarray(result.action.desired_direction, dtype=np.float64)
        dst = direction
        if self._parent_motion is not None and self._local_motion is not None:
            try:
                converted = self._parent_motion.dirAtoP(direction, self._local_motion.pos(), self.getLocalCRS())
                dst = np.asarray(converted, dtype=np.float64).reshape(3)
            except Exception:
                dst = direction
        length = float(np.linalg.norm(dst))
        if length > 1e-8:
            dst = dst / length
        if self._command_mode == "direct":
            motion = {
                "roll": float(result.action.roll),
                "pitch": float(result.action.pitch),
                "yaw": float(result.action.yaw),
                "throttle": float(np.clip(result.action.accel, -1.0, 1.0)),
            }
        else:
            motion = {"dstDir": dst}
            speed = 0.0 if self._local_motion is None else float(np.linalg.norm(self._local_motion.vel()))
            if speed < self._minimum_v:
                motion["dstV"] = float(self._recovery_dst_v)
            else:
                motion["dstThrottle"] = float(np.clip(0.5 * (result.action.accel + 1.0), 0.0, 1.0))
        do_launch = bool(launch and result.action.launch)
        target = self._target_json(result.action.target_id) if do_launch else None
        if target is None:
            do_launch = False
            target = self._empty_track()
        self.commands[name] = {
            "motion": motion,
            "weapon": {
                "launch": do_launch,
                "target": target,
            },
        }
        self._write_decision(name, result, dst, do_launch, target)

    def _write_decision(self, name, result, direction, do_launch: bool, target) -> None:
        """初期ルールベースと同じ decision 形式。ログと模倣用で、飛行そのものは commands を使う。"""
        try:
            if "dstV" in self.commands[name]["motion"]:
                throttle = ("Vel", float(self.commands[name]["motion"]["dstV"]))
            else:
                throttle_value = float(self.commands[name]["motion"].get("dstThrottle", result.action.accel))
                throttle = ("Throttle", throttle_value)
            self.observables[name]["decision"] = {
                "Roll": ("Don't care",),
                "Horizontal": ("Az_NED", float(np.arctan2(direction[1], direction[0]))),
                "Vertical": ("El", float(result.action.pitch)),
                "Throttle": throttle,
                "Fire": (bool(do_launch), target),
            }
        except Exception:
            return

    def _target_json(self, target_id: str):
        track = self._tracks.get(str(target_id))
        if track is None or not hasattr(track, "to_json"):
            return None
        return track.to_json()

    def _empty_track(self):
        try:
            return Track3D().to_json()
        except Exception:
            return {}


def _callable_vector_with_argument(motion, body_axis: np.ndarray) -> np.ndarray | None:
    method = getattr(motion, "dirBtoP", None)
    if not callable(method):
        return None
    try:
        return vector_or_none(method(body_axis))
    except Exception:
        return None
