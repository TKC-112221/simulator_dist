"""学習済みモジュールを1枠だけルールベースへ差し込み、性能差を測る。

被験体はルールベースのパイプラインで、指定した枠だけチェックポイントの学習実装にする。
それを、全部ルールの相手と、予測・危険度・マクロ・ミクロをすべて学習済みにした相手にぶつける。
集中クリティックは戦闘の1ステップから呼ばれないので、差し替え対象に入れない。

例:
  python -m Agents.MyAgent.training.compare_modules \\
    --checkpoint Agents/MyAgent/training_runs/rl/checkpoints/current.pt \\
    --num-fights 3
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

from Agents.MyAgent.agent import ACTION_LEARNED_MODULES


SUBJECTS = ("none",) + ACTION_LEARNED_MODULES + ("all",)
OPPONENTS = ("rule", "learned")


def parse_args():
    parser = argparse.ArgumentParser(description="学習枠を1つずつ差し替えてルールベースと学習済み全体にぶつける")
    parser.add_argument(
        "--checkpoint",
        default="Agents/MyAgent/training_runs/league_sp/checkpoints/current.pt",
    )
    parser.add_argument("--num-fights", type=int, default=3)
    parser.add_argument("--color", choices=("Red", "Blue"), default="Red", help="被験体の色")
    parser.add_argument("--modules", default="", help="カンマ区切り。空なら none と all を含む全枠")
    parser.add_argument("--result-dir", default="results/module_compare")
    parser.add_argument("--time-out", type=float, default=3.0)
    parser.add_argument("--common-dir", default="common")
    parser.add_argument("--make-log", action="store_true")
    return parser.parse_args()


def subject_names(label: str) -> frozenset[str] | None:
    if label == "none":
        return None
    if label == "all":
        return frozenset(ACTION_LEARNED_MODULES)
    return frozenset((label,))


def selected_subjects(raw: str) -> tuple[str, ...]:
    if not str(raw).strip():
        return SUBJECTS
    wanted = [part.strip() for part in str(raw).split(",") if part.strip()]
    unknown = [name for name in wanted if name not in SUBJECTS]
    if unknown:
        raise SystemExit(f"未知のモジュールです: {', '.join(unknown)}。選べるのは {', '.join(SUBJECTS)}")
    return tuple(wanted)


def apply_side(color: str, names: frozenset[str] | None, checkpoint: str) -> None:
    """この色の全機が、次に作られるとき読む環境変数を置く。"""
    side = f"MYAGENT_{color.upper()}_"
    os.environ.pop(side + "FORCE_RULE", None)
    os.environ.pop(side + "LEARNED_MODULES", None)
    os.environ.pop(side + "CHECKPOINT", None)
    if not names:
        os.environ[side + "FORCE_RULE"] = "1"
        return
    os.environ[side + "LEARNED_MODULES"] = ",".join(sorted(names))
    os.environ[side + "CHECKPOINT"] = checkpoint


def clear_global_overrides() -> None:
    for key in (
        "MYAGENT_FORCE_RULE",
        "MYAGENT_CHECKPOINT",
        "MYAGENT_LEARNED_MODULES",
        "MYAGENT_RECORD",
    ):
        os.environ.pop(key, None)
    os.environ["MYAGENT_COMPARE"] = "1"


def agent_info(model_id: str) -> dict:
    return {
        "userModelID": model_id,
        "userModuleID": "Agents.MyAgent",
        "args": {"type": "Fixed"},
    }


def compact_detail(detail: dict, winner: str, color: str) -> dict:
    scores = detail.get("scores") or {}
    return {
        "winner": winner,
        "endReason": detail.get("endReason"),
        "finishedTime": detail.get("finishedTime"),
        "step_count": detail.get("step_count"),
        "numAlives": detail.get("numAlives"),
        "scores": scores,
        "subject_score": scores.get(color),
        "hit_rate": detail.get("hit_rate"),
        "error": bool(detail.get("error")),
        "red_error_message": detail.get("red_error_message") or "",
        "blue_error_message": detail.get("blue_error_message") or "",
    }


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def run_pairing(color: str, num_fights: int, time_out: float, common_dir: str, make_log: bool, movie_dir: str) -> list[dict]:
    from src.fight import Fight
    from src.utils import make_match_info

    red = agent_info("0")
    blue = agent_info("1")
    match_info = make_match_info(
        red=red,
        blue=blue,
        replay=False,
        movie_dir=movie_dir,
        time_out=time_out,
        common_dir=common_dir,
        control_init="random",
        youth=False,
        make_log=make_log,
        visualize=False,
    )
    match_info["replay"] = False
    fighting = Fight(match_info)
    fighting.make_matchInfo()
    fighting.set_match()
    rows = []
    for index in range(num_fights):
        print(f"--- fight {index + 1}/{num_fights} ---", flush=True)
        winner, detail = fighting.run(False)
        row = compact_detail(detail or {}, winner, color)
        rows.append(row)
        print(
            f"winner={winner} subject_score={row['subject_score']} scores={row['scores']}",
            flush=True,
        )
        if row["error"]:
            break
    return rows


def summarize(color: str, pairings: list[dict]) -> dict:
    by_key = {(row["subject"], row["opponent"]): row for row in pairings}
    baseline = by_key.get(("none", "rule"))
    baseline_score = None
    if baseline is not None:
        baseline_score = baseline["mean_subject_score"]
    for row in pairings:
        score = row["mean_subject_score"]
        row["score_minus_rule_baseline"] = None if baseline_score is None or score is None else score - baseline_score
    return {"subject_color": color, "rule_baseline_score": baseline_score, "pairings": pairings}


def print_table(summary: dict) -> None:
    print("\nsubject          opponent   W-L-D    mean_score   delta_vs_all_rule")
    for row in summary["pairings"]:
        delta = row["score_minus_rule_baseline"]
        delta_text = "" if delta is None else f"{delta:+.3f}"
        score = row["mean_subject_score"]
        score_text = "" if score is None else f"{score:.3f}"
        record = f"{row['win']}-{row['loss']}-{row['draw']}"
        print(f"{row['subject']:<16} {row['opponent']:<10} {record:<8} {score_text:<12} {delta_text}")


def main() -> None:
    args = parse_args()
    checkpoint = os.path.abspath(args.checkpoint)
    if not os.path.isfile(checkpoint):
        raise SystemExit(f"チェックポイントがありません: {checkpoint}")
    subjects = selected_subjects(args.modules)
    color = args.color
    opponent_color = "Blue" if color == "Red" else "Red"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.result_dir, stamp)
    os.makedirs(out_dir, exist_ok=True)
    clear_global_overrides()

    pairings = []
    for subject in subjects:
        names = subject_names(subject)
        for opponent in OPPONENTS:
            opponent_names = None if opponent == "rule" else frozenset(ACTION_LEARNED_MODULES)
            print(
                f"\n=== subject={subject} ({color}) vs opponent={opponent} ({opponent_color}) ===",
                flush=True,
            )
            apply_side(color, names, checkpoint)
            apply_side(opponent_color, opponent_names, checkpoint)
            fights = run_pairing(
                color,
                max(int(args.num_fights), 1),
                args.time_out,
                args.common_dir,
                args.make_log,
                out_dir,
            )
            scores = [float(row["subject_score"]) for row in fights if isinstance(row.get("subject_score"), (int, float))]
            pairings.append(
                {
                    "subject": subject,
                    "subject_modules": [] if names is None else sorted(names),
                    "opponent": opponent,
                    "fights": fights,
                    "win": sum(1 for row in fights if row["winner"] == color),
                    "loss": sum(1 for row in fights if row["winner"] == opponent_color),
                    "draw": sum(1 for row in fights if row["winner"] == ""),
                    "mean_subject_score": mean(scores),
                    "mean_hit_rate": mean(
                        [float(row["hit_rate"]) for row in fights if isinstance(row.get("hit_rate"), (int, float))]
                    ),
                }
            )

    summary = summarize(color, pairings)
    path = os.path.join(out_dir, "summary.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=1)
    print_table(summary)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
