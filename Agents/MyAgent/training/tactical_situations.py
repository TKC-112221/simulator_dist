"""戦術的初期化用の非対称な初期配置。

マッチメーカーは青側の箱から赤側を点対称に反転する。
各機の箱を小さくし、symmetric を外すことで、編隊の形は残したまま左右の速度と方位がずれる。

高度は正のメートルで書き、配置では NED の z（下向き正）に直す。
方位は真北 0 度、東回り。
"""

from __future__ import annotations

import math


SLOTS = ("Fighter1", "Fighter2", "Fighter3", "Fighter4")

_TIGHT = (450.0, 450.0, 180.0, 8.0, 5.0)
_FORM = (700.0, 700.0, 250.0, 10.0, 6.0)
_SEARCH = (1600.0, 1200.0, 350.0, 12.0, 8.0)
_SHOT = (400.0, 400.0, 180.0, 10.0, 7.0)
_RING = (800.0, 800.0, 280.0, 10.0, 6.0)


def _heading_box(heading: float, jitter: float) -> tuple[float, float]:
    heading = float(heading) % 360.0
    jitter = abs(float(jitter))
    if jitter <= 0.0:
        return heading, heading
    if heading < jitter:
        return 0.0, heading + jitter
    if heading > 360.0 - jitter:
        return heading - jitter, 360.0
    return heading - jitter, heading + jitter


def _toward(x: float, y: float, tx: float = 0.0, ty: float = 0.0) -> float:
    return math.degrees(math.atan2(tx - x, ty - y)) % 360.0


def _polar(radius: float, heading_deg: float) -> tuple[float, float]:
    """heading_deg は北から東回りの方位。その方向へ radius だけ進んだ位置。"""
    rad = math.radians(heading_deg)
    return radius * math.sin(rad), radius * math.cos(rad)


def _ship(slot: str, x: float, y: float, alt: float, speed: float, heading: float) -> dict:
    return {
        "slot": slot,
        "x": float(x),
        "y": float(y),
        "z": -abs(float(alt)),
        "alt": abs(float(alt)),
        "speed": float(speed),
        "heading": float(heading) % 360.0,
    }


def _pack(name: str, category: str, description: str, aggression: float, ships: list[dict], jitter: tuple[float, ...]) -> dict:
    if len(ships) != 4:
        raise ValueError(f"{name} は 4 機必要です")
    if [ship["slot"] for ship in ships] != list(SLOTS):
        raise ValueError(f"{name} のスロットが Fighter1..4 の順ではありません")
    jx, jy, jz, jv, jh = jitter
    groups = []
    for ship in ships:
        h_low, h_high = _heading_box(ship["heading"], jh)
        groups.append({
            "number": 1,
            "type": "normal",
            "asset_slots": [ship["slot"]],
            # 偽にすると相手は同じ箱から別に引いてから点対称反転する。完全な鏡像にならない。
            "symmetric": False,
            "lower": {
                "pos": [ship["x"] - jx, ship["y"] - jy, ship["z"] - jz],
                "vel": max(210.0, ship["speed"] - jv),
                "heading": h_low,
            },
            "upper": {
                "pos": [ship["x"] + jx, ship["y"] + jy, ship["z"] + jz],
                "vel": ship["speed"] + jv,
                "heading": h_high,
            },
        })
    mean_x = sum(ship["x"] for ship in ships) / 4.0
    mean_y = sum(ship["y"] for ship in ships) / 4.0
    mean_alt = sum(ship["alt"] for ship in ships) / 4.0
    mean_speed = sum(ship["speed"] for ship in ships) / 4.0
    mean_heading = sum(ship["heading"] for ship in ships) / 4.0
    return {
        "name": name,
        "category": category,
        "formation": category,
        "tactic": category,
        "aggressiveness": float(aggression),
        "description": description,
        "pose_bias": [
            mean_x / 20.0,
            (mean_y - 60000.0) / 20.0,
            mean_alt - 10000.0,
            (mean_heading - 180.0) * 15.0,
            (mean_speed - 280.0) * 8.0,
            0.0,
        ],
        "fighters": groups,
        "nominal": ships,
    }


def _wall(y: float, xs: tuple[float, ...], alt: float, speed: float, heading: float, alts=None, speeds=None, headings=None) -> list[dict]:
    ships = []
    for index, slot in enumerate(SLOTS):
        ships.append(_ship(
            slot,
            xs[index],
            y if not isinstance(y, (list, tuple)) else y[index],
            alts[index] if alts else alt,
            speeds[index] if speeds else speed,
            headings[index] if headings else heading,
        ))
    return ships


def tactical_situations() -> list[dict]:
    """数十の初期局面。抽選はこの並びから等確率。"""
    hot = 180.0
    situations = []

    def add(name, category, description, aggression, ships, jitter):
        situations.append(_pack(name, category, description, aggression, ships, jitter))

    # --- エネルギー ---
    add(
        "energy_high_fast_cap", "energy",
        "4機とも高度1万3千m・高速で、比エネルギーが優位なキャップから南下する。",
        0.9,
        _wall(72000.0, (-9000, -3000, 3000, 9000), 13500, 315, hot),
        _FORM,
    )
    add(
        "energy_low_slow", "energy",
        "低高度・低速でエネルギーが劣る横隊。先に高度を取る相手に対する不利な会合。",
        -0.25,
        _wall(68000.0, (-8000, -2500, 2500, 8000), 4200, 230, hot),
        _FORM,
    )
    add(
        "energy_lead_high_wing_low", "energy",
        "前の2機が高く速く、後の2機が低く遅い。先頭がエネルギー優位で入る。",
        0.75,
        [
            _ship("Fighter1", -4000, 78000, 12800, 320, hot),
            _ship("Fighter2", 4000, 78000, 12800, 320, hot),
            _ship("Fighter3", -7000, 62000, 5800, 235, hot),
            _ship("Fighter4", 7000, 62000, 5800, 235, hot),
        ],
        _FORM,
    )
    add(
        "energy_rear_fast", "energy",
        "前の2機は低く遅く、後ろの2機が高く速い。後方エレメントがエネルギーで覆いかぶさる。",
        0.8,
        [
            _ship("Fighter1", -5000, 76000, 7000, 245, hot),
            _ship("Fighter2", 5000, 76000, 7000, 245, hot),
            _ship("Fighter3", -6000, 58000, 12500, 325, hot),
            _ship("Fighter4", 6000, 58000, 12500, 325, hot),
        ],
        _FORM,
    )
    add(
        "energy_ladder", "energy",
        "後ろへ行くほど高く速い4段のはしご。上の機がエネルギーの余裕を持つ。",
        0.7,
        [
            _ship("Fighter1", -2000, 82000, 5500, 235, hot),
            _ship("Fighter2", 2500, 72000, 8000, 265, hot),
            _ship("Fighter3", -1500, 62000, 10800, 300, hot),
            _ship("Fighter4", 3000, 52000, 14000, 325, hot),
        ],
        _TIGHT,
    )
    add(
        "energy_left_high_right_low", "energy",
        "左側2機は高高度高速、右側2機は低高度。左右でエネルギーの非対称がある横隊。",
        0.65,
        [
            _ship("Fighter1", -18000, 74000, 13200, 315, hot),
            _ship("Fighter2", -8000, 74000, 13200, 315, hot),
            _ship("Fighter3", 8000, 70000, 5200, 250, hot),
            _ship("Fighter4", 18000, 70000, 5200, 250, hot),
        ],
        _FORM,
    )
    add(
        "energy_diving_cap", "energy",
        "上限近くの高度から高速で入る。降下に使える位置エネルギーを持った状態。",
        0.85,
        _wall(80000.0, (-12000, -4000, 4000, 12000), 14500, 305, 175.0),
        _FORM,
    )
    add(
        "energy_fast_on_the_deck", "energy",
        "低高度だが非常に速い。高度は捨てて速度のエネルギーだけが残っている。",
        0.55,
        _wall(56000.0, (-7000, -2000, 2000, 7000), 3500, 330, hot),
        _FORM,
    )
    add(
        "energy_offset_high_flank", "energy",
        "編隊全体が東へずれ、高高度・高速。会合軸が中央から外れたエネルギー優位の進入。",
        0.8,
        _wall(64000.0, (28000, 34000, 42000, 50000), 13000, 310, 200.0),
        _FORM,
    )

    # --- フォーメーション ---
    add(
        "form_wall", "formation",
        "間隔6kmの横並び。正面の壁で一斉に南下する。",
        0.5,
        _wall(78000.0, (-9000, -3000, 3000, 9000), 10000, 280, hot),
        _FORM,
    )
    add(
        "form_combat_spread", "formation",
        "間隔16kmの広い戦闘展開。被弾を分けた横隊。",
        0.55,
        _wall(76000.0, (-24000, -8000, 8000, 24000), 10500, 285, hot),
        _SEARCH,
    )
    add(
        "form_trail", "formation",
        "縦8km間隔のトレイル。先頭が射撃し、後続が支援する並び。",
        0.4,
        [
            _ship("Fighter1", 0, 84000, 10000, 280, hot),
            _ship("Fighter2", 0, 76000, 10000, 280, hot),
            _ship("Fighter3", 0, 68000, 10000, 280, hot),
            _ship("Fighter4", 0, 60000, 10000, 280, hot),
        ],
        _TIGHT,
    )
    add(
        "form_echelon_right", "formation",
        "右後方へ下がる梯団。右側から斜めに入る。",
        0.5,
        [
            _ship("Fighter1", -6000, 82000, 10000, 280, hot),
            _ship("Fighter2", 0, 76000, 10000, 280, hot),
            _ship("Fighter3", 6000, 70000, 10000, 280, hot),
            _ship("Fighter4", 12000, 64000, 10000, 280, hot),
        ],
        _FORM,
    )
    add(
        "form_echelon_left", "formation",
        "左後方へ下がる梯団。左側から斜めに入る。",
        0.5,
        [
            _ship("Fighter1", 6000, 82000, 10000, 280, hot),
            _ship("Fighter2", 0, 76000, 10000, 280, hot),
            _ship("Fighter3", -6000, 70000, 10000, 280, hot),
            _ship("Fighter4", -12000, 64000, 10000, 280, hot),
        ],
        _FORM,
    )
    add(
        "form_vic", "formation",
        "先頭1機、左右に翼、さらに後方1機のくさび。",
        0.55,
        [
            _ship("Fighter1", 0, 84000, 10500, 290, hot),
            _ship("Fighter2", -9000, 76000, 10000, 280, hot),
            _ship("Fighter3", 9000, 76000, 10000, 280, hot),
            _ship("Fighter4", 0, 66000, 11000, 285, hot),
        ],
        _FORM,
    )
    add(
        "form_finger_four", "formation",
        "フィンガーフォー。先頭と左翼、右エレメントとその翼が指先のように並ぶ。",
        0.5,
        [
            _ship("Fighter1", -2000, 82000, 10000, 285, hot),
            _ship("Fighter2", -8000, 76000, 10000, 280, hot),
            _ship("Fighter3", 7000, 78000, 10500, 285, hot),
            _ship("Fighter4", 13000, 72000, 10500, 280, hot),
        ],
        _FORM,
    )
    add(
        "form_fluid_four", "formation",
        "フルードフォー。左右に開いた2機と、反対側に下がる後続。",
        0.5,
        [
            _ship("Fighter1", 0, 82000, 10000, 290, hot),
            _ship("Fighter2", -10000, 74000, 9800, 275, hot),
            _ship("Fighter3", 10000, 74000, 9800, 275, hot),
            _ship("Fighter4", -3000, 64000, 11200, 285, hot),
        ],
        _FORM,
    )
    add(
        "form_stacked_pairs", "formation",
        "同じ水平位置で高度だけ3km違う2ペア。上下に重なった横隊。",
        0.45,
        [
            _ship("Fighter1", -6000, 76000, 12500, 285, hot),
            _ship("Fighter2", 6000, 76000, 12500, 285, hot),
            _ship("Fighter3", -5600, 75500, 7500, 275, hot),
            _ship("Fighter4", 6400, 75500, 7500, 275, hot),
        ],
        (250.0, 250.0, 150.0, 8.0, 4.0),
    )
    add(
        "form_box", "formation",
        "前2機・後2機の箱形。左右も前後も間隔を持った四角。",
        0.5,
        [
            _ship("Fighter1", -8000, 82000, 10500, 285, hot),
            _ship("Fighter2", 8000, 82000, 10500, 285, hot),
            _ship("Fighter3", -8000, 68000, 9500, 275, hot),
            _ship("Fighter4", 8000, 68000, 9500, 275, hot),
        ],
        _FORM,
    )
    add(
        "form_offset_flank", "formation",
        "編隊が東に40kmずれ、針路も南西。正面ではなく側面から入る非対称な進入。",
        0.6,
        [
            _ship("Fighter1", 32000, 70000, 11000, 290, 205),
            _ship("Fighter2", 40000, 64000, 11000, 290, 205),
            _ship("Fighter3", 48000, 70000, 10000, 280, 200),
            _ship("Fighter4", 40000, 56000, 12000, 300, 210),
        ],
        _FORM,
    )

    # --- 広い索敵 ---
    add(
        "search_wide_abreast", "search",
        "左右50kmまで開いた横隊。針路を扇状に振り、広い正面を索敵する。",
        0.2,
        _wall(90000.0, (-50000, -18000, 18000, 50000), 10000, 275, hot, headings=(155, 170, 190, 205)),
        _SEARCH,
    )
    add(
        "search_split_pairs", "search",
        "40km以上離れた2個ペア。左右の空域を別々に索敵する。",
        0.25,
        [
            _ship("Fighter1", -42000, 88000, 11000, 280, 155),
            _ship("Fighter2", -34000, 82000, 11000, 280, 160),
            _ship("Fighter3", 36000, 70000, 9000, 275, 205),
            _ship("Fighter4", 46000, 76000, 9000, 275, 200),
        ],
        _SEARCH,
    )
    add(
        "search_fanned_headings", "search",
        "位置は比較的近いが、針路が140度から220度まで扇状。レーダ覆域を横に広げる。",
        0.15,
        _wall(88000.0, (-7000, -2000, 2000, 7000), 10500, 270, hot, headings=(140, 165, 195, 220)),
        _FORM,
    )
    add(
        "search_high_low_lanes", "search",
        "高高度の左レーンと低高度の右レーン。高度も左右も分けて索敵する。",
        0.2,
        [
            _ship("Fighter1", -32000, 86000, 13500, 280, 160),
            _ship("Fighter2", -12000, 80000, 13500, 280, 170),
            _ship("Fighter3", 16000, 84000, 5000, 270, 195),
            _ship("Fighter4", 38000, 76000, 5000, 270, 210),
        ],
        _SEARCH,
    )
    add(
        "search_racetrack", "search",
        "南北ではなく東西に飛んでいる。広い縦深を往復索敵している途中。",
        0.1,
        [
            _ship("Fighter1", -22000, 96000, 11000, 280, 90),
            _ship("Fighter2", 18000, 96000, 11000, 280, 90),
            _ship("Fighter3", -18000, 62000, 9000, 270, 270),
            _ship("Fighter4", 24000, 62000, 9000, 270, 270),
        ],
        _SEARCH,
    )
    add(
        "search_outer_scan", "search",
        "外側2機は内向きに針路を振り、内側2機は正面を見る。広い幅の索敵。",
        0.2,
        [
            _ship("Fighter1", -62000, 92000, 11500, 275, 130),
            _ship("Fighter2", -12000, 84000, 10000, 280, hot),
            _ship("Fighter3", 12000, 84000, 10000, 280, hot),
            _ship("Fighter4", 62000, 92000, 11500, 275, 230),
        ],
        _SEARCH,
    )
    add(
        "search_staggered_lanes", "search",
        "20km間隔の4レーンが前後にずれている。同時に同じ線上を飛んでいない索敵。",
        0.15,
        [
            _ship("Fighter1", -30000, 98000, 10000, 275, hot),
            _ship("Fighter2", -10000, 78000, 10000, 275, hot),
            _ship("Fighter3", 10000, 96000, 11000, 280, hot),
            _ship("Fighter4", 30000, 76000, 9000, 270, hot),
        ],
        _SEARCH,
    )

    # --- 発射直後のクランク・ブレイク ---
    add(
        "postshot_crank_right", "postshot",
        "射程内の距離で、4機とも右へ約60度クランクした直後。機首は相手から外れている。",
        -0.15,
        _wall(18000.0, (-6000, -2000, 2000, 6000), 10000, 290, 240),
        _SHOT,
    )
    add(
        "postshot_crank_left", "postshot",
        "射程内で左へ約55度クランクした直後。左側へビーム気味に逃げている。",
        -0.15,
        _wall(17500.0, (-5000, -1500, 2000, 5500), 10500, 285, 125),
        _SHOT,
    )
    add(
        "postshot_split_crank", "postshot",
        "左の2機は左クランク、右の2機は右クランク。撃ったあと左右へポンプした状態。",
        -0.1,
        [
            _ship("Fighter1", -9000, 19000, 10000, 285, 120),
            _ship("Fighter2", -3000, 17000, 10000, 285, 130),
            _ship("Fighter3", 3000, 19000, 11000, 290, 235),
            _ship("Fighter4", 9000, 16500, 11000, 290, 245),
        ],
        _SHOT,
    )
    add(
        "postshot_beam_notch", "postshot",
        "真横（東）を向き、ほぼビームのノッチに入った直後。接近率を殺している。",
        -0.45,
        [
            _ship("Fighter1", -8000, 16000, 9500, 280, 90),
            _ship("Fighter2", -2000, 18500, 9500, 275, 85),
            _ship("Fighter3", 4000, 15000, 10500, 285, 95),
            _ship("Fighter4", 10000, 17500, 10500, 280, 90),
        ],
        _SHOT,
    )
    add(
        "postshot_drag_cold", "postshot",
        "北へ回頭し、ほぼ背面で冷たい側へ逃げている。発射直後のドラッグ。",
        -0.7,
        _wall(24000.0, (-5000, -1000, 3000, 7000), 9000, 310, 15),
        _SHOT,
    )
    add(
        "postshot_low_notch", "postshot",
        "低高度で西へビームしている。エネルギーを失ったあとのノッチ。",
        -0.6,
        _wall(14000.0, (-4000, 0, 4000, 8000), 4000, 245, 270),
        _SHOT,
    )
    add(
        "postshot_lead_crank_trail_hot", "postshot",
        "前の2機はクランク済み、後ろの2機はまだ相手を向いている。撃った先頭を後続が支える。",
        0.15,
        [
            _ship("Fighter1", -4000, 22000, 11000, 290, 240),
            _ship("Fighter2", 4000, 21000, 11000, 290, 235),
            _ship("Fighter3", -5000, 12000, 9000, 280, hot),
            _ship("Fighter4", 5000, 11000, 9000, 280, hot),
        ],
        _SHOT,
    )
    add(
        "postshot_break_turn", "postshot",
        "4機がばらばらの方位でブレイクの旋回中。一斉には揃っていない回避。",
        -0.35,
        [
            _ship("Fighter1", -7000, 20000, 11500, 260, 200),
            _ship("Fighter2", -1000, 16000, 8000, 270, 230),
            _ship("Fighter3", 5000, 21000, 10000, 255, 150),
            _ship("Fighter4", 11000, 15000, 6500, 250, 100),
        ],
        _SHOT,
    )
    add(
        "postshot_high_crank_low_beam", "postshot",
        "上の2機は高高度でクランク、下の2機は低高度で真横のビーム。回避の形が上下で違う。",
        -0.2,
        [
            _ship("Fighter1", -5000, 20000, 13500, 300, 230),
            _ship("Fighter2", 4000, 18500, 13500, 300, 225),
            _ship("Fighter3", -3000, 14000, 4500, 260, 90),
            _ship("Fighter4", 6000, 12500, 4500, 255, 275),
        ],
        _SHOT,
    )

    # --- 中央を囲む ---
    ring = []
    for index, bearing in enumerate((25.0, 55.0, 85.0, 115.0)):
        x, y = _polar(34000.0, bearing)
        ring.append(_ship(SLOTS[index], x, y, 11000, 295, _toward(x, y)))
    add(
        "surround_northeast_arc", "surround",
        "北東の弧に展開し、機首は原点へ。相手は点対称で南西に出るので、中心の会合点を外側から囲む。",
        0.75,
        ring,
        _RING,
    )
    corners = []
    for index, (bearing, radius) in enumerate(((40.0, 38000.0), (140.0, 36000.0), (220.0, 40000.0), (310.0, 34000.0))):
        x, y = _polar(radius, bearing)
        corners.append(_ship(SLOTS[index], x, y, 10000 + index * 400, 290, _toward(x, y)))
    add(
        "surround_four_corners", "surround",
        "四隅から中心へ入る。中央の会合点を四方から囲んだ状態。",
        0.7,
        corners,
        _RING,
    )
    add(
        "surround_pincer_on_center", "surround",
        "中央付近に遅い2機、左右40kmに高く速い挟撃。中央の塊を外側が囲む。",
        0.8,
        [
            _ship("Fighter1", -2000, 3500, 8000, 240, hot),
            _ship("Fighter2", 2500, -2000, 7500, 235, 20),
            _ship("Fighter3", -40000, 8000, 12000, 310, _toward(-40000, 8000)),
            _ship("Fighter4", 42000, 6000, 12500, 315, _toward(42000, 6000)),
        ],
        _RING,
    )
    anchor = [_ship("Fighter1", 0, 4000, 7000, 235, hot)]
    for index, bearing in enumerate((30.0, 90.0, 150.0)):
        x, y = _polar(36000.0, bearing)
        anchor.append(_ship(SLOTS[index + 1], x, y, 11500, 305, _toward(x, y)))
    add(
        "surround_anchor_and_ring", "surround",
        "中央に遅いアンカー1機、残り3機が外周から中心へ向かう。中央の機体を外側が囲む。",
        0.7,
        anchor,
        _RING,
    )
    north = []
    for index, bearing in enumerate((-40.0, -15.0, 15.0, 40.0)):
        x, y = _polar(42000.0, bearing)
        north.append(_ship(SLOTS[index], x, y, 12000, 300, _toward(x, y)))
    add(
        "surround_north_arc", "surround",
        "北側の広い弧から中心へ針路を取る。南側に反転して出る相手の弧を、外側から見ている。",
        0.65,
        north,
        _RING,
    )
    add(
        "surround_offset_bracket", "surround",
        "北西と南東の隅から斜めに挟む。中央にいる相手を対角から囲む非対称な包囲。",
        0.75,
        [
            _ship("Fighter1", -48000, 28000, 11500, 300, _toward(-48000, 28000)),
            _ship("Fighter2", -32000, 18000, 10000, 285, _toward(-32000, 18000)),
            _ship("Fighter3", 30000, -12000, 11000, 295, _toward(30000, -12000)),
            _ship("Fighter4", 50000, -4000, 12500, 305, _toward(50000, -4000)),
        ],
        _RING,
    )
    add(
        "surround_wide_over_center", "surround",
        "中央に低い餌が1機、北側の高い3機がそれに被さる。中央の塊を高高度から囲む。",
        0.85,
        [
            _ship("Fighter1", 0, 2000, 6000, 230, hot),
            _ship("Fighter2", -38000, 40000, 13000, 310, _toward(-38000, 40000)),
            _ship("Fighter3", -4000, 44000, 12500, 305, _toward(-4000, 44000)),
            _ship("Fighter4", 36000, 38000, 13500, 315, _toward(36000, 38000)),
        ],
        _RING,
    )
    return situations


def situation_by_index(index: int) -> dict:
    rows = tactical_situations()
    return rows[int(index) % len(rows)]


def situation_by_name(name: str) -> dict | None:
    for item in tactical_situations():
        if item["name"] == name:
            return item
    return None


def frames_from_situation(scenario: dict, length: int = 3, own_slot: str = "Fighter4") -> list[dict]:
    """名目配置を、端の機から見た観測列にする。相手は点対称の位置に置く。"""
    ships = list(scenario.get("nominal") or [])
    if len(ships) < 2:
        return []
    own = next((ship for ship in ships if ship["slot"] == own_slot), ships[-1])
    allies = [ship for ship in ships if ship is not own]
    headings = [ship["heading"] for ship in ships]
    mean = sum(headings) / len(headings)
    rad = math.radians(mean)
    team_forward = [math.sin(rad), math.cos(rad), 0.0]

    def velocity(ship):
        head = math.radians(ship["heading"])
        return [ship["speed"] * math.sin(head), ship["speed"] * math.cos(head), 0.0]

    def invert_ship(ship, suffix: str):
        head = (ship["heading"] + 180.0) % 360.0
        speed = ship["speed"]
        hrad = math.radians(head)
        return {
            "id": f"bandit-{suffix}",
            "position": [-ship["x"], -ship["y"], ship["z"]],
            "velocity": [speed * math.sin(hrad), speed * math.cos(hrad), 0.0],
            "alive": True,
        }

    frames = []
    own_vel = velocity(own)
    for step in range(max(int(length), 1)):
        dt = float(step)
        frames.append({
            "time": dt,
            "dt": 1.0,
            "team_forward": team_forward,
            "ownship": {
                "id": own["slot"],
                "team": "Blue",
                "position": [
                    own["x"] + own_vel[0] * dt,
                    own["y"] + own_vel[1] * dt,
                    own["z"],
                ],
                "velocity": own_vel,
                "forward": [own_vel[0], own_vel[1], 0.0],
                "altitude": own["alt"],
                "remaining_missiles": 4,
                "initial_missiles": 4,
                "launchable": True,
                "flying_missiles": 0,
                "fuel_remaining": 2000.0,
                "alive": True,
            },
            "allies": [
                {
                    "id": ship["slot"],
                    "position": [
                        ship["x"] + velocity(ship)[0] * dt,
                        ship["y"] + velocity(ship)[1] * dt,
                        ship["z"],
                    ],
                    "velocity": velocity(ship),
                    "alive": True,
                }
                for ship in allies
            ],
            "enemies": [invert_ship(ship, ship["slot"]) for ship in ships],
        })
    return frames
