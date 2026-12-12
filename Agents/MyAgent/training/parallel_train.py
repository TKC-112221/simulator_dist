"""収集と学習を並列起動するエントリ。

例:
  python -m Agents.MyAgent.training.parallel_train --store runs/parallel --mode offline
  python -m Agents.MyAgent.training.parallel_train --store runs/rl --mode fight \\
      --finetune-cycles 3

ステージは、損失や収益の改善が止まったら次へ進む。回数で区切るときは --advance count。
"""

from __future__ import annotations

import os


def _apply_thread_env() -> None:
    """子プロセスの import より前に、OpenMP のスレッド数を固定する。"""
    if os.environ.get("MYAGENT_PIN_THREADS") == "1":
        count = "1"
    else:
        count = os.environ.get("MYAGENT_LEARNER_THREADS")
        if not count:
            return
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = count


_apply_thread_env()

import argparse
import multiprocessing as mp
import time

from Agents.MyAgent.training.collector import CollectorConfig, EpisodeCollector
from Agents.MyAgent.training.curriculum import load_curriculum, resolve_finetune_cycles
from Agents.MyAgent.training.envs.missile_evasion import build_evasion_frames
from Agents.MyAgent.training.envs.scripted_micro import mutate_frames_for_phase
from Agents.MyAgent.training.tactical_init import TacticalPool, build_offline_episode, uses_tactical_init
import torch

from Agents.MyAgent.training.learner_worker import LearnerConfig, LearnerWorker


def available_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _limit_torch_threads(count: int) -> None:
    torch.set_num_threads(max(1, int(count)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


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
    roster_offset: int = 0,
    rule_league: bool = False,
    until_done: bool = False,
) -> None:
    _limit_torch_threads(1)
    league_source = "rule" if rule_league else source
    config = CollectorConfig(
        store_root=store_root,
        mode=mode,
        source=league_source,
        phase=phase_hint,
        rule_league=rule_league,
    )
    collector = EpisodeCollector(config)
    collector._roster_cursor = int(roster_offset)
    if not rule_league:
        try:
            collector.collect_doctrine_library()
        except Exception as exc:
            print(f"collector doctrine library failed: {type(exc).__name__}: {exc}", flush=True)
    if mode == "offline":
        # 回数で打ち切ると、BC のあいだに収集が終わり p1 で自己対戦待ちが永久になる。
        # 学習プロセスと並べるときはカリキュラム完了までスクリプト標的を書き続ける。
        base = _offline_frames(12)
        round_index = 0
        limit = None if until_done else max(int(offline_rounds), 1)
        while limit is None or round_index < limit:
            curriculum = load_curriculum(store_root)
            if curriculum is not None and curriculum.phase == "done":
                return
            phase = phase_hint
            if curriculum is not None:
                phase = curriculum.active_subphase()
                collector.config.phase = phase
                # P7 中は policy_version に ft を含めるため source を selfplay 寄りに
                if curriculum.phase == "p7" and not rule_league:
                    collector.config.source = "selfplay" if source != "rule" else source
            frames = base
            if phase == "p3_micro":
                frames = [build_evasion_frames(length=4, seed=round_index) for _ in range(4)]
            elif phase in ("p1_micro", "p2_micro", "p4_micro"):
                frames = [mutate_frames_for_phase(ep, phase, rng=None) for ep in base]
            elif phase == "p4b_danger":
                frames = [
                    build_evasion_frames(length=4, seed=round_index),
                    build_evasion_frames(length=4, seed=round_index + 17),
                    base[0],
                    base[1 % len(base)],
                ]
            elif uses_tactical_init(phase):
                pool = TacticalPool.ensure(os.path.join(store_root, "tactical_pool.json"))
                frames = []
                for index in range(4):
                    scenario = pool.sample()
                    episode = build_offline_episode(scenario, length=3)
                    frames.append(episode or base[index % len(base)])
            collector.collect_offline(frames)
            round_index += 1
            if limit is None:
                time.sleep(0.2)
        return
    collector.config.source = "rule" if rule_league else source
    while True:
        curriculum = load_curriculum(store_root)
        if curriculum is not None:
            if curriculum.phase == "done":
                time.sleep(2.0)
                continue
            collector.config.phase = curriculum.active_subphase()
        written = collector.collect_fight_once()
        if written is None:
            time.sleep(1.0)


def learner_main(
    store_root: str,
    updates: int | None,
    rule_fraction: float,
    finetune_cycles: int,
    finetune_steps_per_phase: int,
    start_phase: str,
    batch_episodes: int,
    advance_mode: str = "progress",
    progress_patience: int = 5,
    progress_min_updates: int = 10,
    progress_tol: float = 0.02,
    progress_max_updates: int = 0,
) -> None:
    import signal

    _limit_torch_threads(int(os.environ.get("MYAGENT_LEARNER_THREADS", "2")))

    def _stop(signum, _frame):
        raise SystemExit(128 + int(signum))

    signal.signal(signal.SIGTERM, _stop)
    worker = LearnerWorker(
        LearnerConfig(
            store_root=store_root,
            rule_fraction=rule_fraction,
            min_episodes_before_train=1,
            max_updates=updates,
            batch_episodes=batch_episodes,
            sleep_s=0.2,
            finetune_cycles=finetune_cycles,
            finetune_steps_per_phase=finetune_steps_per_phase,
            start_phase=start_phase,
            require_bc_checkpoint=False if start_phase == "bc" else True,
            advance_mode=advance_mode,
            progress_patience=progress_patience,
            progress_min_updates=progress_min_updates,
            progress_relative_tol=progress_tol,
            progress_max_updates=progress_max_updates,
        )
    )
    worker.run(max_updates=updates)


def parse_args():
    parser = argparse.ArgumentParser(description="Parallel collect + learn")
    parser.add_argument("--store", default="Agents/MyAgent/training_runs/parallel")
    parser.add_argument("--mode", choices=("offline", "fight"), default="offline")
    parser.add_argument("--source", choices=("rule", "selfplay"), default="rule")
    parser.add_argument("--learner-updates", type=int, default=None,
                        help="全体の更新上限。未指定ならカリキュラムが終わるまで続ける")
    parser.add_argument("--advance", choices=("progress", "count"), default="progress",
                        help="progress は損失や収益が頭打ちなら次ステージ。count はステージごとの更新回数")
    parser.add_argument("--progress-patience", type=int, default=5,
                        help="この窓のあいだ改善が止まれば、そのステージは十分とみなす")
    parser.add_argument("--progress-min-updates", type=int, default=10,
                        help="各ステージで、少なくともこの回数は更新してから進む")
    parser.add_argument("--progress-tol", type=float, default=0.02,
                        help="直近の窓が前の窓よりこの割合以上良くなければ十分")
    parser.add_argument("--progress-max-updates", type=int, default=0,
                        help="1ステージの安全上限。0 なら従来の回数の4倍（最低40）")
    parser.add_argument("--offline-rounds", type=int, default=5)
    parser.add_argument("--rule-fraction", type=float, default=0.2)
    parser.add_argument("--collector-only", action="store_true")
    parser.add_argument("--learner-only", action="store_true")
    parser.add_argument("--finetune-cycles", type=int, default=None,
                        help="P7 周回数。0 でスキップ。未指定時は MYAGENT_FINETUNE_CYCLES または 0")
    parser.add_argument("--finetune-steps-per-phase", type=int, default=10)
    parser.add_argument("--start-phase", default="bc",
                        help="開始位相（テスト用）。本番は bc から")
    parser.add_argument("--num-collectors", type=int, default=None,
                        help="収集プロセス数。未指定時は、学習も動かすなら全コア-1、収集のみなら全コア")
    parser.add_argument("--batch-episodes", type=int, default=32,
                        help="学習 1 回が読むエピソード数")
    parser.add_argument("--rule-league", type=int, default=None,
                        help="ドクトリン同士の収集プロセス数。fight の既定は 1。0 で止める")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.store, exist_ok=True)
    finetune_cycles = resolve_finetune_cycles(args.finetune_cycles)
    cores = available_cpus()
    if args.num_collectors is None:
        reserve = 0 if args.collector_only else 1
        num_collectors = max(1, cores - reserve)
    else:
        num_collectors = max(1, args.num_collectors)
    ctx = mp.get_context("spawn")
    procs = []
    # 学習と同時の offline は、ミクロ位相に入ったあとも収集を残す。
    until_done = (not args.collector_only) and args.learner_updates is None and args.mode == "offline"
    if not args.learner_only:
        os.environ["MYAGENT_PIN_THREADS"] = "1"
        for index in range(num_collectors):
            procs.append(
                ctx.Process(
                    target=collector_main,
                    args=(args.store, args.mode, args.source, args.offline_rounds, args.start_phase, index, False, until_done),
                    name=f"collector-{index}",
                )
            )
        for proc in procs:
            proc.start()
        os.environ.pop("MYAGENT_PIN_THREADS", None)
    rule_league = args.rule_league
    if rule_league is None:
        rule_league = 1 if args.mode == "fight" and not args.learner_only else 0
    if rule_league > 0 and not args.learner_only:
        os.environ["MYAGENT_PIN_THREADS"] = "1"
        for index in range(rule_league):
            procs.append(
                ctx.Process(
                    target=collector_main,
                    args=(args.store, "fight", "rule", args.offline_rounds, args.start_phase, 1000 + index, True),
                    name=f"rule-league-{index}",
                )
            )
        for proc in procs[len(procs) - rule_league:]:
            if not proc.is_alive():
                proc.start()
        os.environ.pop("MYAGENT_PIN_THREADS", None)
    if not args.collector_only:
        os.environ["MYAGENT_LEARNER_THREADS"] = "2"
        learner_args = (
            args.store,
            args.learner_updates,
            args.rule_fraction,
            finetune_cycles,
            args.finetune_steps_per_phase,
            args.start_phase,
            args.batch_episodes,
            args.advance,
            args.progress_patience,
            args.progress_min_updates,
            args.progress_tol,
            args.progress_max_updates,
        )
        if args.learner_only:
            # 単独学習は親プロセスで回す。spawn 子が孤児化して
            # curriculum / checkpoint を奪い合うのを防ぐ。
            try:
                learner_main(*learner_args)
            finally:
                os.environ.pop("MYAGENT_LEARNER_THREADS", None)
            return
        learner = ctx.Process(target=learner_main, args=learner_args, name="learner")
        learner.start()
        procs.append(learner)
        os.environ.pop("MYAGENT_LEARNER_THREADS", None)
    for proc in procs:
        proc.join()


if __name__ == "__main__":
    main()
