"""収集と学習を並列起動するエントリ。

例:
  python -m Agents.MyAgent.training.parallel_train --store runs/parallel --mode offline
  python -m Agents.MyAgent.training.parallel_train --store runs/rl --mode fight \\
      --finetune-cycles 3 --finetune-steps-per-phase 50
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

from Agents.MyAgent.training.collector import CollectorConfig, EpisodeCollector
from Agents.MyAgent.training.curriculum import load_curriculum, resolve_finetune_cycles
from Agents.MyAgent.training.envs.missile_evasion import build_evasion_frames
from Agents.MyAgent.training.envs.scripted_micro import mutate_frames_for_phase
from Agents.MyAgent.training.learner_worker import LearnerConfig, LearnerWorker


def _own(time_s: float = 0.0):
    return {
        "time": time_s,
        "dt": 1.0,
        "team_forward": [0.0, 1.0, 0.0],
        "ownship": {
            "id": "own",
            "team": "Blue",
            "position": [0.0, 0.0, -10000.0],
            "velocity": [0.0, 300.0, 0.0],
            "forward": [0.0, 1.0, 0.0],
            "altitude": 10000.0,
            "remaining_missiles": 4,
            "initial_missiles": 4,
            "launchable": True,
            "flying_missiles": 0,
            "fuel_remaining": 2000.0,
            "alive": True,
        },
        "enemies": [{
            "id": "bandit",
            "position": [0.0, 80000.0, -10000.0],
            "velocity": [0.0, -250.0, 0.0],
            "alive": True,
        }],
    }


def _offline_frames(n: int = 8) -> list[list[dict]]:
    episodes = []
    for _ in range(n):
        episodes.append([_own(float(t)) for t in range(3)])
    return episodes


def collector_main(
    store_root: str,
    mode: str,
    source: str,
    offline_rounds: int,
    phase_hint: str = "collect",
) -> None:
    config = CollectorConfig(store_root=store_root, mode=mode, source=source, phase=phase_hint)
    collector = EpisodeCollector(config)
    if mode == "offline":
        base = _offline_frames(12)
        for round_index in range(max(offline_rounds, 1)):
            curriculum = load_curriculum(store_root)
            phase = phase_hint
            if curriculum is not None:
                phase = curriculum.active_subphase()
                collector.config.phase = phase
                # P7 中は policy_version に ft を含めるため source を selfplay 寄りに
                if curriculum.phase == "p7":
                    collector.config.source = "selfplay" if source != "rule" else source
            frames = base
            if phase == "p3_micro" and round_index % 2 == 0:
                frames = [build_evasion_frames(length=4, seed=round_index) for _ in range(4)]
            elif phase in ("p2_micro", "p4_micro"):
                frames = [mutate_frames_for_phase(ep, phase, rng=None) for ep in base]
            collector.collect_offline(frames)
            time.sleep(0.2)
        return
    collector.config.source = source
    while True:
        curriculum = load_curriculum(store_root)
        if curriculum is not None:
            collector.config.phase = curriculum.active_subphase()
        collector.collect_fight_once()
        time.sleep(0.5)


def learner_main(
    store_root: str,
    updates: int,
    rule_fraction: float,
    finetune_cycles: int,
    finetune_steps_per_phase: int,
    start_phase: str,
) -> None:
    worker = LearnerWorker(
        LearnerConfig(
            store_root=store_root,
            rule_fraction=rule_fraction,
            min_episodes_before_train=1,
            max_updates=updates,
            sleep_s=0.2,
            finetune_cycles=finetune_cycles,
            finetune_steps_per_phase=finetune_steps_per_phase,
            start_phase=start_phase,
            require_bc_checkpoint=False if start_phase == "bc" else True,
        )
    )
    worker.run(max_updates=updates)


def parse_args():
    parser = argparse.ArgumentParser(description="Parallel collect + learn")
    parser.add_argument("--store", default="Agents/MyAgent/training_runs/parallel")
    parser.add_argument("--mode", choices=("offline", "fight"), default="offline")
    parser.add_argument("--source", choices=("rule", "selfplay"), default="rule")
    parser.add_argument("--learner-updates", type=int, default=20)
    parser.add_argument("--offline-rounds", type=int, default=5)
    parser.add_argument("--rule-fraction", type=float, default=0.2)
    parser.add_argument("--collector-only", action="store_true")
    parser.add_argument("--learner-only", action="store_true")
    parser.add_argument("--finetune-cycles", type=int, default=None,
                        help="P7 周回数。0 でスキップ。未指定時は MYAGENT_FINETUNE_CYCLES または 0")
    parser.add_argument("--finetune-steps-per-phase", type=int, default=10)
    parser.add_argument("--start-phase", default="bc",
                        help="開始位相（テスト用）。本番は bc から")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.store, exist_ok=True)
    finetune_cycles = resolve_finetune_cycles(args.finetune_cycles)
    ctx = mp.get_context("spawn")
    procs = []
    if not args.learner_only:
        procs.append(
            ctx.Process(
                target=collector_main,
                args=(args.store, args.mode, args.source, args.offline_rounds, args.start_phase),
                name="collector",
            )
        )
    if not args.collector_only:
        procs.append(
            ctx.Process(
                target=learner_main,
                args=(
                    args.store,
                    args.learner_updates,
                    args.rule_fraction,
                    finetune_cycles,
                    args.finetune_steps_per_phase,
                    args.start_phase,
                ),
                name="learner",
            )
        )
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()


if __name__ == "__main__":
    main()
