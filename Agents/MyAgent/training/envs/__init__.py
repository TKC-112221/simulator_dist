"""学習用シナリオ・コマンド注入。提出用 agent.py は汚さない。"""

from .missile_evasion import build_evasion_frames, evasion_command
from .scripted_micro import (
    aggressiveness_for_phase,
    build_scripted_command,
    mutate_frames_for_phase,
)

__all__ = [
    "aggressiveness_for_phase",
    "build_evasion_frames",
    "build_scripted_command",
    "evasion_command",
    "mutate_frames_for_phase",
]
