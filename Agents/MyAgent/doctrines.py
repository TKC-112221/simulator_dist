"""フォーメーション・戦術・攻撃性を変えたルールベースの対戦相手。

空の doctrine は従来の単一ルールのまま。名前を付けると、編隊の並び、
射撃後の動き、回避の閾値、攻撃性が切り替わる。

学習バッファでは、このルールで飛んだ側を戦術の見本（source=rule）にし、
同じ試合の相手側をその対処（source=selfplay）にする。陣営は試合ごとに
入れ替え、どちらの向きからでも両方を残す。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Doctrine:
    name: str
    formation: str
    tactic: str
    aggression: float
    description: str
    k_shoot: float = 0.25
    k_break: float = 0.2
    n_msl_simul: int = 1
    threat_evade: float = 0.45
    spacing_m: float = 4000.0
    trail_m: float = 0.0
    altitude_split_m: float = 0.0
    h_normal: float = 12000.0
    h_evasion: float = 4000.0
    flank_deg: float = 0.0
    crank_deg: float = 70.0
    crank_hold_s: float = 10.0
    split_targets: bool = False
    cold_wing: bool = False
    theta_evasion_deg: float = -45.0
    nose_align_deg: float = 25.0


DOCTRINES: tuple[Doctrine, ...] = (
    Doctrine(
        "wall_commit", "wall", "commit", 0.75,
        "横並びの壁で、中程度の攻撃性のまま一斉に前進して射程で撃つ。",
        spacing_m=5000.0, k_shoot=0.48, k_break=0.12, threat_evade=0.70, n_msl_simul=2,
    ),
    Doctrine(
        "spread_commit", "spread", "commit", 0.70,
        "間隔の広い横隊。被弾を分けつつ、各自が正面の敵へ進む。",
        spacing_m=14000.0, k_shoot=0.48, threat_evade=0.65, n_msl_simul=2,
    ),
    Doctrine(
        "trail_cover", "trail", "mutual", 0.45,
        "先頭が射撃し、後続は間隔を空けて別目標をカバーする。",
        trail_m=9000.0, spacing_m=1500.0, split_targets=True, k_shoot=0.42, threat_evade=0.60,
    ),
    Doctrine(
        "echelon_flank", "echelon", "flank", 0.65,
        "斜めの梯団で外側から入り、近づいてから内側へ巻く。",
        spacing_m=7000.0, trail_m=5000.0, flank_deg=40.0, k_shoot=0.42, threat_evade=0.60,
    ),
    Doctrine(
        "high_low_split", "high_low", "commit", 0.60,
        "偶数機は高く、奇数機は低く。高度を分けて同じ目標方面へ進む。",
        spacing_m=4000.0, altitude_split_m=3500.0, h_normal=11000.0,
        k_shoot=0.48, threat_evade=0.65, n_msl_simul=2,
    ),
    Doctrine(
        "pincer_bracket", "pincer", "bracket", 0.85,
        "大きく開いて挟み、左右で別の敵を狙う。",
        spacing_m=18000.0, split_targets=True, k_shoot=0.45, threat_evade=0.70, n_msl_simul=2,
    ),
    Doctrine(
        "banzai_merge", "wall", "banzai", 1.0,
        "狭い間隔でマージまで突っ込んで、早く・複数発撃つ。回避は遅い。",
        spacing_m=2500.0, k_shoot=0.50, k_break=0.08, threat_evade=0.80,
        n_msl_simul=2, nose_align_deg=40.0, theta_evasion_deg=-25.0,
    ),
    Doctrine(
        "crank_shooter", "wall", "crank", 0.50,
        "射程に入って撃ったあと、目標から斜めに外してビーム気味に逃げる。",
        spacing_m=6000.0, k_shoot=0.32, crank_deg=75.0, crank_hold_s=12.0,
    ),
    Doctrine(
        "notch_defender", "spread", "notch", -0.35,
        "ミサイルを見たらすぐ真横にノッチする。攻撃性は低い。",
        spacing_m=10000.0, threat_evade=0.22, crank_deg=90.0, k_shoot=0.22, k_break=0.35,
    ),
    Doctrine(
        "drag_bait", "trail", "drag", 0.80,
        "先頭が熱い側を押し、後続は冷たい側へ回ってミサイルを引きずる。",
        trail_m=12000.0, cold_wing=True, k_shoot=0.30, spacing_m=2000.0,
    ),
    Doctrine(
        "grinder_recommit", "spread", "grinder", 0.75,
        "撃ったら短いクランク、その後また機首を戻して撃ち直す。",
        spacing_m=8000.0, k_shoot=0.30, crank_deg=55.0, crank_hold_s=6.0, threat_evade=0.50,
    ),
    Doctrine(
        "sniper_standoff", "wall", "sniper", 0.10,
        "遠い射程で一度撃ってから、早めに下がる。近距離の格闘は避ける。",
        spacing_m=4000.0, k_shoot=0.62, k_break=0.50, threat_evade=0.30,
        nose_align_deg=15.0, h_evasion=8000.0,
    ),
    Doctrine(
        "low_ingress", "low", "commit", 0.85,
        "低い高度で壁形のまま入り、回避高度も低めに取る。",
        spacing_m=5000.0, h_normal=5500.0, h_evasion=2500.0, threat_evade=0.70, k_shoot=0.45, n_msl_simul=2,
    ),
    Doctrine(
        "high_cap_beam", "high", "beam", 0.05,
        "高いキャップから、近づいたらほぼ真横にビームして距離を保つ。",
        spacing_m=8000.0, h_normal=14500.0, h_evasion=12000.0,
        threat_evade=0.30, crank_deg=85.0, k_shoot=0.40, k_break=0.40,
    ),
    Doctrine(
        "mutual_wall", "wall", "mutual", 0.60,
        "横並びのまま、隣と別の敵を割り当てて同時に処理する。",
        spacing_m=6000.0, split_targets=True, k_shoot=0.45, threat_evade=0.65, n_msl_simul=2,
    ),
    Doctrine(
        "aggressive_echelon", "echelon", "banzai", 0.95,
        "斜めの梯団で高い攻撃性。複数発を許可し、離脱は遅い。",
        spacing_m=8000.0, trail_m=4000.0, flank_deg=20.0,
        k_shoot=0.40, k_break=0.10, threat_evade=0.70, n_msl_simul=2, nose_align_deg=35.0,
    ),
)


def doctrine_names() -> tuple[str, ...]:
    return tuple(item.name for item in DOCTRINES)


def get_doctrine(name: str) -> Doctrine | None:
    key = str(name or "").strip()
    for item in DOCTRINES:
        if item.name == key:
            return item
    return None


def config_overrides(name: str) -> dict:
    """RuleBasedConfig へ載せる差分。未知の名前は空で、従来ルールのままになる。"""
    item = get_doctrine(name)
    if item is None:
        return {}
    return {
        "doctrine": item.name,
        "formation": item.formation,
        "tactic": item.tactic,
        "approach_aggression": float(item.aggression),
        "k_shoot": float(item.k_shoot),
        "k_break": float(item.k_break),
        "n_msl_simul": int(item.n_msl_simul),
        "threat_evade": float(item.threat_evade),
        "spacing_m": float(item.spacing_m),
        "trail_m": float(item.trail_m),
        "altitude_split_m": float(item.altitude_split_m),
        "h_normal": float(item.h_normal),
        "h_evasion": float(item.h_evasion),
        "flank_deg": float(item.flank_deg),
        "crank_deg": float(item.crank_deg),
        "crank_hold_s": float(item.crank_hold_s),
        "split_targets": bool(item.split_targets),
        "cold_wing": bool(item.cold_wing),
        "theta_evasion_deg": float(item.theta_evasion_deg),
        "nose_align_deg": float(item.nose_align_deg),
    }


def slot_index(own_id: str, ally_ids: list[str]) -> tuple[int, int]:
    """機体 ID の昇順で、編隊内の固定スロットを決める。"""
    ordered = sorted({str(own_id), *(str(item) for item in ally_ids)})
    return ordered.index(str(own_id)), len(ordered)


def _flat_unit(vector) -> np.ndarray:
    horizontal = np.array([float(vector[0]), float(vector[1]), 0.0], dtype=np.float64)
    length = float(np.linalg.norm(horizontal))
    if length < 1e-8:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return horizontal / length


def _rotate(direction, angle_rad: float) -> np.ndarray:
    horizontal = _flat_unit(direction)
    cosine = float(np.cos(angle_rad))
    sine = float(np.sin(angle_rad))
    return np.array(
        [
            cosine * horizontal[0] - sine * horizontal[1],
            sine * horizontal[0] + cosine * horizontal[1],
            0.0,
        ],
        dtype=np.float64,
    )


def altitude_command(slot: int, formation: str, h_normal: float, altitude_split_m: float) -> float:
    if formation == "high_low":
        sign = 1.0 if slot % 2 == 0 else -1.0
        return float(h_normal + sign * altitude_split_m)
    return float(h_normal)


def classify_intent(
    *,
    tactic: str,
    aggression: float,
    threat: float,
    threat_evade: float,
    engagement: float,
    breaking: bool,
    has_target: bool,
    has_missile: bool,
    slot: int,
    time: float,
    crank_until: float,
    withdraw_until: float,
    k_shoot: float,
    crank_hold_s: float,
    cold_wing: bool,
) -> tuple[float, str, float, float]:
    """意図、攻撃性、次のクランク終了時刻、次の離脱終了時刻。"""
    if time < withdraw_until:
        return -0.7, "WITHDRAW", crank_until, withdraw_until
    if time < crank_until and tactic in ("crank", "grinder", "beam"):
        return 0.0, "CRANK", crank_until, withdraw_until
    if tactic == "notch" and (has_missile or threat >= threat_evade):
        return -0.9, "NOTCH", crank_until, withdraw_until
    if tactic == "beam" and has_target and (has_missile or engagement < 0.75):
        return -0.2, "BEAM", crank_until, withdraw_until
    if threat >= threat_evade or (breaking and threat >= 0.2):
        return -1.0, "EVADE", crank_until, withdraw_until
    if cold_wing and slot > 0 and not has_missile:
        return -0.15, "DRAG", crank_until, withdraw_until
    if not has_target:
        return 0.2, "ADVANCE", crank_until, withdraw_until
    # 前進する戦術は射程の奥で離脱しない。ビームや狙撃はここで距離を切る。
    if breaking and tactic not in {"commit", "banzai", "mutual", "flank", "bracket"}:
        return -0.5, "WITHDRAW", crank_until, withdraw_until
    next_crank = crank_until
    next_withdraw = withdraw_until
    if engagement <= k_shoot:
        if tactic in ("crank", "grinder"):
            next_crank = time + max(float(crank_hold_s), 1.0)
        if tactic == "sniper":
            next_withdraw = time + 20.0
    return float(np.clip(aggression, -1.0, 1.0)), "APPROACH", next_crank, next_withdraw


def aim_direction(
    own_position,
    team_forward,
    ally_positions,
    own_id: str,
    ally_ids: list[str],
    target_position,
    intent: str,
    *,
    formation: str,
    tactic: str,
    spacing_m: float,
    trail_m: float,
    flank_deg: float,
    crank_deg: float,
) -> np.ndarray | None:
    """水平の目標方位。None はミサイル回避を呼び出し側に任せる。"""
    if intent == "EVADE":
        return None
    forward = _flat_unit(team_forward)
    right = np.array([-forward[1], forward[0], 0.0], dtype=np.float64)
    slot, count = slot_index(own_id, ally_ids)
    center = slot - (count - 1) / 2.0
    if center > 0.05:
        sign = 1.0
    elif center < -0.05:
        sign = -1.0
    else:
        sign = 1.0 if slot % 2 == 0 else -1.0
    own = np.asarray(own_position, dtype=np.float64)

    if intent in ("CRANK", "NOTCH", "BEAM"):
        reference = forward if target_position is None else np.asarray(target_position, dtype=np.float64) - own
        if intent == "NOTCH":
            angle = 90.0
        elif intent == "BEAM":
            angle = max(float(crank_deg), 80.0)
        else:
            angle = float(crank_deg)
        return _rotate(reference, float(np.deg2rad(sign * angle)))
    if intent == "DRAG":
        return _flat_unit(-forward + right * 0.65 * sign)
    if intent == "WITHDRAW":
        return _flat_unit(-forward + right * 0.25 * center)

    points = [own]
    points.extend(np.asarray(position, dtype=np.float64) for position in ally_positions)
    centroid = np.mean(np.stack(points), axis=0)
    spacing = float(spacing_m)
    trail = 0.0
    if formation in ("trail", "echelon", "column"):
        trail = float(trail_m) * slot
    if formation in ("trail", "column"):
        spacing = 0.0
    aim = centroid + forward * 25000.0 + right * center * spacing - forward * trail
    if target_position is not None:
        target = np.asarray(target_position, dtype=np.float64)
        distance = float(np.linalg.norm(target - own))
        gate = 28000.0 if formation == "pincer" else 50000.0
        near = float(np.clip((gate - distance) / max(gate, 1.0), 0.0, 1.0))
        hot = target + right * center * min(spacing, 2000.0)
        aim = (1.0 - near) * aim + near * hot
    if tactic == "flank" and flank_deg and (
        target_position is None or float(np.linalg.norm(np.asarray(target_position) - own)) > 30000.0
    ):
        turned = _rotate(aim - own, float(np.deg2rad(flank_deg * sign)))
        aim = own + turned * 20000.0
    return _flat_unit(aim - own)
