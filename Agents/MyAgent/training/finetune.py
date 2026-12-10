"""P7 周回ファインチューニングのヘルパ。"""

from __future__ import annotations

import os

from Agents.MyAgent.training.curriculum import (
    FINETUNE_SUBPHASES,
    CurriculumState,
    resolve_finetune_cycles,
)


def configure_finetune(
    state: CurriculumState,
    *,
    finetune_cycles: int | None = None,
    finetune_steps_per_phase: int | None = None,
) -> CurriculumState:
    state.finetune_cycles_total = resolve_finetune_cycles(finetune_cycles)
    if finetune_steps_per_phase is not None:
        state.finetune_steps_per_phase = max(int(finetune_steps_per_phase), 1)
    return state


def should_run_finetune(state: CurriculumState) -> bool:
    return state.finetune_cycles_total > 0 and state.phase in ("p7", "p6_hindsight", "done")


def finetune_checkpoint_name(cycle: int) -> str:
    return f"finetune-c{int(cycle)}"


def _cpu_state(blob):
    import torch

    if isinstance(blob, torch.Tensor):
        return blob.detach().cpu()
    if isinstance(blob, dict):
        return {key: _cpu_state(value) for key, value in blob.items()}
    return blob


def save_finetune_checkpoint(store, substitute, cycle: int) -> str:
    version = finetune_checkpoint_name(cycle)
    run_id = getattr(store, "training_run_id", "") or ""
    if run_id:
        version = f"{version}-{run_id}"
    return store.publish_checkpoint(_cpu_state(substitute.state_dict()), version)


def describe_finetune(state: CurriculumState) -> dict:
    return {
        "phase": state.phase,
        "finetune_cycle": state.finetune_cycle,
        "finetune_cycles_total": state.finetune_cycles_total,
        "finetune_subphase": (
            FINETUNE_SUBPHASES[state.finetune_sub_index % len(FINETUNE_SUBPHASES)]
            if state.phase == "p7"
            else ""
        ),
        "finetune_steps_per_phase": state.finetune_steps_per_phase,
    }
