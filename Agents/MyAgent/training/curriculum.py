"""カリキュラム位相・freeze マップ・昇格・P7 周回。"""

from __future__ import annotations

import json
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

# 本編の既定更新回数（Learner が参照）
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
    # テストや短縮ラン用。None なら DEFAULT_UPDATES
    phase_budgets: dict[str, int] | None = None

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


def advance(state: CurriculumState) -> CurriculumState:
    """1 更新後に呼ぶ。予算を使い切ったら次位相へ。"""
    state.phase_updates += 1
    state.global_updates += 1
    if state.phase_updates < state.updates_budget():
        return state

    state.phase_updates = 0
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
