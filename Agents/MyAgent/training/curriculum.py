"""カリキュラム位相・freeze マップ・昇格・P7 周回。"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Iterable


# 本編の順序。p7 は finetune_cycles>0 のときだけ入る。
MAIN_PHASES: tuple[str, ...] = (
    "bc",
    "p0_predictor",
    "p1_micro",
    "p2_micro",
    "p3_micro",
    "p4_micro",
    "p4b_danger",
    "p5_macro",
    "p6_hindsight",
)

FINETUNE_SUBPHASES: tuple[str, ...] = (
    "p0_predictor",
    "p1_micro",
    "p2_micro",
    "p3_micro",
    "p4_micro",
    "p4b_danger",
    "p5_macro",
    "p6_hindsight",
)

# 復号した操作が命令にこれだけ近ければ、ミクロのステージを進めてよい。
MICRO_FOLLOW_PHASES: tuple[str, ...] = ("p1_micro", "p2_micro", "p3_micro", "p4_micro")
MICRO_HEADING_GATE_DEG = 15.0
MICRO_SPEED_GATE_MPS = 20.0

# 更新してよいコンポーネント名（LearnedSubstitute の属性）
FREEZE_MAP: dict[str, frozenset[str]] = {
    "bc": frozenset({"predictor", "danger_model", "macro", "micro", "critic"}),
    "p0_predictor": frozenset({"predictor"}),
    "p1_micro": frozenset({"micro"}),
    "p2_micro": frozenset({"micro"}),
    "p3_micro": frozenset({"micro"}),
    "p4_micro": frozenset({"micro"}),
    "p4b_danger": frozenset({"danger_model"}),
    "p5_macro": frozenset({"macro", "critic"}),
    "p6_hindsight": frozenset({"macro", "critic"}),
    "p7": frozenset(),  # サブフェーズで決める
}

# count モードの既定更新回数。progress モードでは安全上限の基準にだけ使う。
DEFAULT_UPDATES: dict[str, int] = {
    "bc": 20,
    "p0_predictor": 30,
    "p1_micro": 40,
    "p2_micro": 40,
    "p3_micro": 50,
    "p4_micro": 50,
    "p4b_danger": 30,
    "p5_macro": 60,
    "p6_hindsight": 60,
}

DEFAULT_FINETUNE_STEPS = 10

# スクリプト標的でミクロが終わるまで、シミュレータには学習重みを出さない。
LEARNED_FIGHT_PHASES = frozenset({"p5_macro", "p6_hindsight", "p7"})


def learned_fights_ready(state: CurriculumState | None) -> bool:
    """マクロ位相に入ってから、学習側を試合に出す。"""
    return state is not None and state.phase in LEARNED_FIGHT_PHASES


@dataclass
class CurriculumState:
    phase: str = "bc"
    phase_updates: int = 0
    global_updates: int = 0
    finetune_cycle: int = 0
    finetune_cycles_total: int = 0
    finetune_steps_per_phase: int = DEFAULT_FINETUNE_STEPS
    finetune_sub_index: int = 0
    bc_ready: bool = False
    require_bc_checkpoint: bool = True
    # テストや count モード用。None なら DEFAULT_UPDATES
    phase_budgets: dict[str, int] | None = None
    # progress モードが今のステージで見た指標。昇格で空に戻す。
    progress_values: list[float] = field(default_factory=list)
    progress_scope: str = ""

    def active_trainable(self) -> frozenset[str]:
        if self.phase == "p7":
            sub = FINETUNE_SUBPHASES[self.finetune_sub_index % len(FINETUNE_SUBPHASES)]
            return FREEZE_MAP[sub]
        return FREEZE_MAP.get(self.phase, frozenset())

    def active_subphase(self) -> str:
        if self.phase == "p7":
            return FINETUNE_SUBPHASES[self.finetune_sub_index % len(FINETUNE_SUBPHASES)]
        return self.phase

    def updates_budget(self) -> int:
        if self.phase == "p7":
            return max(int(self.finetune_steps_per_phase), 1)
        budgets = self.phase_budgets or DEFAULT_UPDATES
        return max(int(budgets.get(self.phase, 20)), 1)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "CurriculumState":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in payload.items() if k in known})


def apply_freeze(substitute, trainable: Iterable[str]) -> None:
    """trainable 以外の requires_grad を落とす。"""
    allowed = set(trainable)
    for name in ("predictor", "danger_model", "macro", "micro", "critic"):
        component = getattr(substitute, name)
        enable = name in allowed
        for tensor in component.parameters():
            tensor.requires_grad_(enable)


def unfreeze_all(substitute) -> None:
    for name in ("predictor", "danger_model", "macro", "micro", "critic"):
        for tensor in getattr(substitute, name).parameters():
            tensor.requires_grad_(True)


def next_main_phase(phase: str) -> str | None:
    try:
        index = MAIN_PHASES.index(phase)
    except ValueError:
        return None
    if index + 1 >= len(MAIN_PHASES):
        return None
    return MAIN_PHASES[index + 1]


def phase_progress_cap(state: CurriculumState, override: int = 0) -> int:
    """改善が続くステージを止めないための上限。0 は位相ごとの既定から決める。"""
    if int(override) > 0:
        return int(override)
    if state.phase == "p7":
        base = max(int(state.finetune_steps_per_phase), 1)
    else:
        budgets = state.phase_budgets or DEFAULT_UPDATES
        base = max(int(budgets.get(state.phase, 20)), 1)
    return max(base * 4, 40)


def stage_metric(phase: str, stats: dict) -> tuple[float | None, bool]:
    """そのステージの進み具合。(値, 大きいほど良い)。空バッチは測らない。"""
    try:
        samples = float(stats.get("samples", 1.0))
    except (TypeError, ValueError):
        samples = 0.0
    if samples <= 0.0:
        return None, False
    loss_keys = {"bc": "bc_loss", "p0_predictor": "pred_loss", "p4b_danger": "danger_loss"}
    if phase in loss_keys:
        key = loss_keys[phase]
        if key not in stats:
            return None, False
        return float(stats[key]), False
    if phase in MICRO_FOLLOW_PHASES and "follow_heading_deg" in stats and "follow_speed_mps" in stats:
        heading = float(stats["follow_heading_deg"]) / MICRO_HEADING_GATE_DEG
        speed = float(stats["follow_speed_mps"]) / MICRO_SPEED_GATE_MPS
        return heading + speed, False
    if phase in ("p1_micro", "p2_micro", "p3_micro", "p4_micro", "p5_macro", "p6_hindsight"):
        if "mean_return" in stats:
            return float(stats["mean_return"]), True
        if "value_loss" in stats:
            return float(stats["value_loss"]), False
    return None, False


def micro_follow_met(stats: dict) -> bool | None:
    """追従誤差が測れていなければ None。方位 15° 以内かつ速度 20m/s 以内で True。"""
    if "follow_heading_deg" not in stats or "follow_speed_mps" not in stats:
        return None
    try:
        heading = float(stats["follow_heading_deg"])
        speed = float(stats["follow_speed_mps"])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(heading) or not math.isfinite(speed):
        return None
    return heading <= MICRO_HEADING_GATE_DEG and speed <= MICRO_SPEED_GATE_MPS


def apply_micro_follow_gate(
    phase: str,
    stats: dict,
    ready: bool | None,
    reason: str,
    *,
    phase_updates: int,
    budget: int,
    cap: int,
) -> tuple[bool | None, str]:
    """回数や頭打ちだけでミクロを終えない。上限まで命令追従を待つ。"""
    if phase not in MICRO_FOLLOW_PHASES:
        return ready, reason
    try:
        samples = float(stats.get("samples", 0.0))
    except (TypeError, ValueError):
        samples = 0.0
    if samples <= 0.0 or micro_follow_met(stats) is not False:
        return ready, reason
    if phase_updates + 1 >= max(int(cap), 1):
        return True, "cap"
    past_budget = phase_updates + 1 >= max(int(budget), 1)
    if ready is True or (ready is None and past_budget):
        return False, "follow"
    return ready, reason


def _still_improving(previous: float, recent: float, higher: bool, relative_tol: float, abs_tol: float) -> bool:
    delta = (recent - previous) if higher else (previous - recent)
    scale = max(abs(previous), abs(recent), 1e-3)
    return delta > max(float(abs_tol), float(relative_tol) * scale)


def consider_progress(
    state: CurriculumState,
    value: float | None,
    *,
    higher: bool,
    patience: int,
    min_updates: int,
    relative_tol: float,
    abs_tol: float,
    max_updates: int,
) -> tuple[bool, str]:
    """直近の窓が前の窓より良くなっていなければ、そのステージは十分とみなす。"""
    scope = f"{state.phase}:{state.active_subphase()}"
    if state.progress_scope != scope:
        state.progress_scope = scope
        state.progress_values = []
    if value is not None and math.isfinite(float(value)):
        state.progress_values.append(float(value))
        keep = max(int(min_updates), int(patience) * 4, 8)
        if len(state.progress_values) > keep:
            state.progress_values = state.progress_values[-keep:]
    if state.phase_updates + 1 >= max(int(max_updates), 1):
        return True, "cap"
    window = max(int(patience), 1)
    needed = max(int(min_updates), window * 2)
    if len(state.progress_values) < needed:
        return False, "warmup"
    recent = sum(state.progress_values[-window:]) / window
    previous = sum(state.progress_values[-2 * window:-window]) / window
    if _still_improving(previous, recent, higher, relative_tol, abs_tol):
        return False, "improving"
    return True, "plateau"


def _reset_progress(state: CurriculumState) -> None:
    state.progress_values = []
    state.progress_scope = ""


def advance(state: CurriculumState, *, ready: bool | None = None) -> CurriculumState:
    """1 更新後に呼ぶ。ready が None のときは更新回数、指定時はその判定で次位相へ。"""
    state.phase_updates += 1
    state.global_updates += 1
    if ready is None:
        ready = state.phase_updates >= state.updates_budget()
    if not ready:
        return state

    state.phase_updates = 0
    _reset_progress(state)
    if state.phase == "p7":
        state.finetune_sub_index += 1
        if state.finetune_sub_index >= len(FINETUNE_SUBPHASES):
            state.finetune_sub_index = 0
            state.finetune_cycle += 1
            if state.finetune_cycle >= state.finetune_cycles_total:
                # 完了。位相は p7 のまま据え置き（追加更新は no-op 側で扱う）
                state.phase = "done"
        return state

    nxt = next_main_phase(state.phase)
    if nxt is None:
        if state.finetune_cycles_total > 0:
            state.phase = "p7"
            state.finetune_cycle = 0
            state.finetune_sub_index = 0
        else:
            state.phase = "done"
        return state
    state.phase = nxt
    if state.phase == "p0_predictor":
        state.bc_ready = True
    return state


def publish_curriculum(store_root: str, state: CurriculumState) -> str:
    path = os.path.join(store_root, "checkpoints", "curriculum.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(state.to_dict(), handle, ensure_ascii=False, indent=2)
    os.replace(temp, path)
    return path


def load_curriculum(store_root: str) -> CurriculumState | None:
    path = os.path.join(store_root, "checkpoints", "curriculum.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return CurriculumState.from_dict(json.load(handle))


def resolve_finetune_cycles(cli_value: int | None = None) -> int:
    if cli_value is not None:
        return max(int(cli_value), 0)
    env = os.environ.get("MYAGENT_FINETUNE_CYCLES")
    if env is None or env == "":
        return 0
    return max(int(env), 0)
