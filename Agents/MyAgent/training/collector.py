"""エピソード収集ワーカー。

- offline: フレーム列からルール教師ロールアウト（テスト・ウォームアップ用）
- fight: validate と同じ Fight を軽量設定で回し、シンク経由でバッファへ書く
収集中は学習しない。チェックポイントは試合前に読み直すだけ。
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass

import numpy as np
import torch

from Agents.MyAgent.agent import LearnedSubstitute
from Agents.MyAgent.training.bc import BehaviorCloningTrainer, collect_bc_episode_with_features
from Agents.MyAgent.training.recording import MetricsLogger, TrajectoryBuffer, split_episode_by_team
from Agents.MyAgent.training.rollout import collect_macro_rl_episode, collect_micro_rl_episode
from Agents.MyAgent.training.outcomes import stamp_terminal
from Agents.MyAgent.training.runtime_sink import FightEpisodeSink, install_sink
from Agents.MyAgent.training.shared_buffer import SharedReplayStore, _subsample_steps
from Agents.MyAgent.training.tactical_init import (
    TacticalPool,
    clear_opening_aggressiveness,
    fighter_groups,
    set_opening_aggressiveness,
    uses_tactical_init,
)


# 時間内に勝負がつく側。毎試合、どちらかがこのどちらかになる。
CLOSING_DOCTRINES = ("spread_commit", "drag_bait")


@dataclass
class CollectorConfig:
    store_root: str
    mode: str = "offline"  # offline | fight
    source: str = "rule"  # rule | selfplay
    phase: str = "collect"
    max_episodes: int = 200
    max_bytes: int = 800_000_000
    # 保存前にステップを間引く。長い試合の 100MB JSON が学習時 OOM の主因。
    max_episode_steps: int = 384
    poll_checkpoint_s: float = 2.0
    # fight 用（validate.py 相当の既定を軽量化）
    myagent_module_path: str = "Agents/MyAgent"
    opponent_module_path: str = "Agents/BenchMark"
    myagent_id: str = "0"
    opponent_id: str = "1"
    common_dir: str = "common"
    color: str = "Red"
    time_out: float = 3.0
    youth: int = 0
    # True なら相手も MyAgent のドクトリンにし、両陣営の軌跡を別エピソードで残す。
    use_roster: bool = True
    # 学習中の方策を混ぜず、ドクトリン同士の試合だけをルールバッファへ書く。
    rule_league: bool = False
    # この秒数を超えた試合はバッファへ書かない。同じ組み合わせも再戦しない。
    max_match_seconds: float = 500.0


class EpisodeCollector:
    def __init__(self, config: CollectorConfig):
        self.config = config
        self.store = SharedReplayStore(
            config.store_root,
            max_episodes=config.max_episodes,
            max_bytes=config.max_bytes,
        )
        os.makedirs(os.path.join(config.store_root, "collector"), exist_ok=True)
        self.events = MetricsLogger(os.path.join(config.store_root, "collector", "events.jsonl"))
        self._roster_cursor = 0
        self._done_matchups = self._load_done_matchups()

    def collect_offline(self, frame_episodes: list[list[dict]], count: int | None = None) -> int:
        """オフラインフレームから軌道を書く。ミクロ RL 位相では確率的ロールアウト。"""
        trainer = BehaviorCloningTrainer()
        written = 0
        episodes = frame_episodes if count is None else frame_episodes[:count]
        micro_phases = {"p1_micro", "p2_micro", "p3_micro", "p4_micro"}
        macro_phases = {"p5_macro", "p6_hindsight"}
        for index, frames in enumerate(episodes):
            path, version = self.store.latest_checkpoint()
            buffer = TrajectoryBuffer(keep_last=8)
            episode_id = f"offline-{int(time.time())}-{index}-{uuid.uuid4().hex[:6]}"
            phase = self.config.phase
            if phase in micro_phases and path:
                substitute = LearnedSubstitute()
                try:
                    blob = torch.load(path, map_location="cpu", weights_only=False)
                    substitute.load_state_dict(blob["state_dict"])
                except Exception:
                    substitute = trainer.substitute
                episode = collect_micro_rl_episode(
                    substitute,
                    frames,
                    buffer,
                    episode_id,
                    phase=phase,
                    policy_version=version or "learner",
                    source="selfplay",
                )
            elif phase in macro_phases and path:
                substitute = LearnedSubstitute()
                try:
                    blob = torch.load(path, map_location="cpu", weights_only=False)
                    substitute.load_state_dict(blob["state_dict"])
                except Exception:
                    substitute = trainer.substitute
                episode = collect_macro_rl_episode(
                    substitute,
                    frames,
                    buffer,
                    episode_id,
                    phase=phase,
                    policy_version=version or "learner",
                    source="selfplay",
                )
            else:
                episode = collect_bc_episode_with_features(trainer, frames, buffer, episode_id)
                if phase == "p4b_danger":
                    # 危険度位相は接近弾のラベルをオンポリシー枠へ残す。ルール見本に混ぜると埋もれる。
                    episode.source = "selfplay"
                    episode.policy_version = "danger-teacher"
                else:
                    episode.source = "rule"
                    episode.policy_version = "rule-teacher"
            episode.phase = phase
            episode.meta.update({"collector": "offline", "checkpoint": path or ""})
            self.store.add_episode(episode)
            written += 1
        return written

    def collect_fight_once(self) -> str | None:
        """Fight を 1 試合回して共有バッファへ書く。ASRCAISim が無い環境では None。"""
        try:
            Fight, make_match_info, BaseValidator = self._import_fight()
        except Exception as exc:
            # ホストの Python にはシミュレータが無く、ここで黙って返すと
            # 学習側は自己対戦 0 件のまま待ち続ける。
            self._note_simulator_unavailable(exc)
            return None

        if not self.config.rule_league:
            # フル試合の前に、ミクロ位相のスクリプト標的を書いておく。試合が落ちても残る。
            self._collect_scripted_micro()

        checkpoint, version = self.store.latest_checkpoint()
        source = self.config.source
        if source == "selfplay" and not self._learned_fights_ready():
            # ミクロがスクリプト標的を終えるまで、試合はルール同士にする。
            source = "rule"
            version = "rule-teacher"
            checkpoint = None
        elif source == "selfplay" and not checkpoint:
            # 学習重みがまだ無いときはルール収集に落とす
            source = "rule"
            version = "rule-teacher"
            checkpoint = None

        if self.config.rule_league:
            source = "rule"
            version = "rule-league"
        roster = self._next_unused_roster(source) if self.config.use_roster else None
        if self.config.use_roster and roster is None:
            self._note("matchups_exhausted", source=source, done=float(len(self._done_matchups)))
            time.sleep(2.0)
            return None
        matchup_key = self._matchup_key(roster, source) if roster is not None else ""
        sides = self._apply_roster_env(source, checkpoint, version, roster)
        if self.config.rule_league:
            for spec in sides.values():
                doctrine = str(spec.get("doctrine") or "rule")
                spec["source"] = "rule"
                spec["viewpoint"] = "tactic"
                spec["policy_version"] = f"rule-league-{doctrine}"
        os.environ["MYAGENT_RECORD"] = "1"
        os.environ["MYAGENT_PHASE"] = self.config.phase
        if roster is None:
            if source == "selfplay" and checkpoint:
                from Agents.MyAgent.agent import ACTION_LEARNED_MODULES

                os.environ["MYAGENT_CHECKPOINT"] = checkpoint
                os.environ["MYAGENT_LEARNED_MODULES"] = ",".join(ACTION_LEARNED_MODULES)
                os.environ.pop("MYAGENT_FORCE_RULE", None)
            else:
                os.environ.pop("MYAGENT_CHECKPOINT", None)
                os.environ.pop("MYAGENT_LEARNED_MODULES", None)
                os.environ["MYAGENT_FORCE_RULE"] = "1"

        opponent_path = "Agents/MyAgent" if roster is not None else self.config.opponent_module_path
        if roster is not None:
            self.config.color = roster["learner_color"]
        validator = BaseValidator(
            myagent_id=self.config.myagent_id,
            myagent_module_path=self.config.myagent_module_path,
            opponent_id=self.config.opponent_id,
            opponent_module_path=opponent_path,
            common_dir=self.config.common_dir,
            youth=bool(self.config.youth),
        )
        if self.config.color == "Blue":
            red, blue = validator.opponent_info, validator.agent_info
        else:
            red, blue = validator.agent_info, validator.opponent_info

        scenario = self._roster_scenario(roster, source) if roster is not None else self._sample_tactical_scenario()
        self._arm_value_guided_exploration(scenario)
        match_info = make_match_info(
            red=red,
            blue=blue,
            replay=False,
            movie_dir=self.config.store_root,
            time_out=self.config.time_out,
            common_dir=self.config.common_dir,
            control_init="random",
            youth=bool(self.config.youth),
            make_log=False,
            visualize=False,
        )
        # make_match_info は replay=False だと replay キーを付けないことがある
        match_info["replay"] = False
        match_info["max_sim_time"] = float(self.config.max_match_seconds)
        if scenario and scenario.get("fighters"):
            match_info["tactical_scenario"] = scenario
            match_info["tactical_initial_states"] = fighter_groups(scenario)

        sink = FightEpisodeSink()
        episode_id = f"fight-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        sink.begin(
            episode_id,
            phase=self.config.phase,
            policy_version=version if source == "selfplay" else "rule-teacher",
            source=source,
            color=self.config.color,
            tactical=str((scenario or {}).get("name") or ""),
            doctrine=str((roster or {}).get("doctrine") or ""),
            matchup=matchup_key,
        )
        install_sink(sink)
        path = None
        winner = ""
        self._note(
            "fight_begin",
            source=source,
            tactical=str((scenario or {}).get("name") or ""),
            doctrine=str((roster or {}).get("doctrine") or ""),
            learner=str((roster or {}).get("learner_color") or self.config.color),
            matchup=matchup_key,
        )
        try:
            fighting = Fight(match_info)
            fighting.make_matchInfo()
            fighting.set_match()
            winner, detail = fighting.run(False)
            episode = sink.finish()
            sim_seconds = self._episode_sim_seconds(episode, detail)
            # 上限ちょうどで切った試合は残す。大きく超えたものだけ捨てる。
            if sim_seconds > float(self.config.max_match_seconds) + 1.5:
                if matchup_key:
                    self._mark_matchup_done(matchup_key, reason="overtime", seconds=sim_seconds)
                self._note(
                    "discard_overtime",
                    source=source,
                    winner=str(winner),
                    seconds=float(sim_seconds),
                    limit=float(self.config.max_match_seconds),
                    matchup=matchup_key,
                    steps=float(len(episode.steps) if episode is not None else 0),
                )
                return None
            # 時間切れの引き分けは勝敗が無い。バッファを埋め、自己対戦の枠を待たせない。
            if str(winner) == "Draw" and sim_seconds >= float(self.config.max_match_seconds) - 1.5:
                if matchup_key:
                    self._mark_matchup_done(matchup_key, reason="draw", seconds=sim_seconds)
                self._note(
                    "discard_draw",
                    source=source,
                    winner=str(winner),
                    seconds=float(sim_seconds),
                    limit=float(self.config.max_match_seconds),
                    matchup=matchup_key,
                    steps=float(len(episode.steps) if episode is not None else 0),
                )
                return None
            if matchup_key:
                self._mark_matchup_done(matchup_key, reason="saved", seconds=sim_seconds)
            if episode is not None and episode.steps:
                episode.meta.update(
                    {
                        "winner": winner,
                        "endReason": detail.get("endReason"),
                        "scores": detail.get("scores"),
                        "step_count": detail.get("step_count"),
                        "error": detail.get("error"),
                        "sim_seconds": sim_seconds,
                        "matchup": matchup_key,
                    }
                )
                pieces = split_episode_by_team(episode, sides) if sides else [episode]
                saved = []
                for piece in pieces:
                    if not piece.steps:
                        continue
                    piece.meta.update(
                        {
                            "winner": winner,
                            "endReason": detail.get("endReason"),
                            "scores": detail.get("scores"),
                            "step_count": detail.get("step_count"),
                            "error": detail.get("error"),
                            "sim_seconds": sim_seconds,
                            "matchup": matchup_key,
                            "league": "rule" if self.config.rule_league else piece.meta.get("league", ""),
                        }
                    )
                    stamp_terminal(piece)
                    before_steps = len(piece.steps)
                    if self._downsample_episode(piece):
                        self._note(
                            "downsample_episode",
                            source=piece.source,
                            before=float(before_steps),
                            after=float(len(piece.steps)),
                            limit=float(self.config.max_episode_steps),
                            matchup=matchup_key,
                        )
                    saved.append(self.store.add_episode(piece))
                    self._note(
                        "saved",
                        source=piece.source,
                        steps=float(len(piece.steps)),
                        winner=str(winner),
                        team=str(piece.meta.get("team") or ""),
                        viewpoint=str(piece.meta.get("viewpoint") or ""),
                        doctrine=str(piece.meta.get("doctrine") or ""),
                        seconds=float(sim_seconds),
                        matchup=matchup_key,
                    )
                path = saved[-1] if saved else None
            else:
                self._note("empty_episode", source=source, winner=str(winner), matchup=matchup_key)
        except Exception as exc:
            self._note("error", source=source, error=f"{type(exc).__name__}: {exc}", matchup=matchup_key)
            raise
        finally:
            install_sink(None)
            self._clear_roster_env()
            clear_opening_aggressiveness()
        return path

    def collect_doctrine_library(self) -> int:
        """各ドクトリンを、両陣営の向きでルール教師としてバッファへ書く。"""
        from Agents.MyAgent.agent import (
            ObservationHistory,
            build_rule_based_pipeline,
            config_for_doctrine,
            parse_step,
        )
        from Agents.MyAgent.doctrines import DOCTRINES
        from Agents.MyAgent.training.bc import attach_bc_features
        from Agents.MyAgent.training.outcomes import attach_future
        from Agents.MyAgent.training.tactical_init import element_frames

        written = 0
        for item in DOCTRINES:
            config = config_for_doctrine(item.name)
            for team, sign in (("Red", 1.0), ("Blue", -1.0)):
                pipeline = build_rule_based_pipeline(config)
                frames = element_frames(team, sign)
                buffer = TrajectoryBuffer(keep_last=4)
                episode = buffer.start_episode(
                    f"doctrine-{item.name}-{team}",
                    self.config.phase,
                    policy_version=f"doctrine-{item.name}",
                    source="rule",
                    doctrine=item.name,
                    formation=item.formation,
                    tactic=item.tactic,
                    aggression=float(item.aggression),
                    viewpoint="tactic",
                    team=team,
                    collector="doctrine-library",
                )
                parsed = []
                for frame in frames:
                    parsed.append(parse_step(frame))
                    history = ObservationHistory(tuple(parsed[-8:]))
                    step = pipeline.step(history)
                    features = attach_bc_features(history, step)
                    # ドクトリン短軌道にも危険度の教師を残す（実被弾が無いのでルール危険度を代理）。
                    danger_proxy = float(getattr(getattr(step, "danger", None), "danger_index", 0.0) or 0.0)
                    buffer.add_pipeline_step(
                        episode,
                        step,
                        teacher=step,
                        features=features,
                        events={
                            "doctrine": item.name,
                            "intent": pipeline.macro.last_intent,
                            "viewpoint": "tactic",
                            "reward": 0.0,
                            "team_reward": 0.0,
                            "danger_label": danger_proxy,
                        },
                    )
                for index in range(len(parsed) - 1):
                    attach_future(episode.steps[index], parsed[index], parsed[index + 1])
                self.store.add_episode(episode)
                written += 1
        self._note("doctrine_library", episodes=float(written))
        return written

    def _matchup_ledger_path(self) -> str:
        return os.path.join(self.config.store_root, "collector", "matchups_done.jsonl")

    def _load_done_matchups(self) -> set[str]:
        path = self._matchup_ledger_path()
        done: set[str] = set()
        if not os.path.isfile(path):
            return done
        try:
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key = str(payload.get("key") or "").strip()
                    if key:
                        done.add(key)
        except OSError:
            return done
        return done

    def _mark_matchup_done(self, key: str, *, reason: str, seconds: float = 0.0) -> None:
        key = str(key or "").strip()
        if not key:
            return
        self._done_matchups.add(key)
        path = self._matchup_ledger_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        row = {"ts": time.time(), "key": key, "reason": reason, "seconds": float(seconds)}
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _matchup_key(self, roster: dict | None, source: str) -> str:
        if not roster:
            return ""
        kind = "rule-league" if self.config.rule_league else str(source or "rule")
        return "|".join(
            (
                kind,
                str(roster.get("red") or ""),
                str(roster.get("blue") or ""),
                str(roster.get("situation") or ""),
            )
        )

    def _downsample_episode(self, episode) -> bool:
        limit = int(self.config.max_episode_steps)
        if limit <= 0 or episode is None or len(episode.steps) <= limit:
            return False
        episode.steps = _subsample_steps(list(episode.steps), limit)
        meta = dict(episode.meta or {})
        meta["downsampled_to"] = int(limit)
        episode.meta = meta
        return True

    def _episode_sim_seconds(self, episode, detail: dict | None) -> float:
        detail = detail or {}
        for key in ("sim_seconds", "elapsed"):
            if key in detail:
                try:
                    return float(detail[key])
                except (TypeError, ValueError):
                    pass
        times = []
        if episode is not None:
            for step in episode.steps or []:
                try:
                    times.append(float(getattr(step, "time", 0.0)))
                except (TypeError, ValueError):
                    continue
        if times:
            return float(max(times))
        try:
            return float(detail.get("step_count") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _roster_at(self, cursor: int) -> dict:
        from Agents.MyAgent.doctrines import doctrine_names
        from Agents.MyAgent.training.tactical_situations import situation_by_index

        names = doctrine_names()
        count = len(names)
        other = names[(cursor // 2) % count]
        closer = CLOSING_DOCTRINES[(cursor // 2) % len(CLOSING_DOCTRINES)]
        if other == closer:
            closer = CLOSING_DOCTRINES[(CLOSING_DOCTRINES.index(closer) + 1) % len(CLOSING_DOCTRINES)]
        situation = situation_by_index(cursor)
        learner_is_red = cursor % 2 == 0
        learner_color = "Red" if learner_is_red else "Blue"
        opponent_color = "Blue" if learner_is_red else "Red"
        # 自己対戦の相手は、距離を詰めて勝負がつく側。ルール同士も片側は同じ。
        if learner_is_red:
            red_name, blue_name = other, closer
        else:
            red_name, blue_name = closer, other
        return {
            "doctrine": closer,
            "other": other,
            "learner_color": learner_color,
            "opponent_color": opponent_color,
            "red": red_name,
            "blue": blue_name,
            "situation": situation["name"],
        }

    def _next_roster(self) -> dict:
        cursor = int(self._roster_cursor)
        self._roster_cursor = cursor + 1
        return self._roster_at(cursor)

    def _next_unused_roster(self, source: str) -> dict | None:
        """未実施のドクトリン×配置だけを返す。尽きたら None。"""
        from Agents.MyAgent.doctrines import doctrine_names
        from Agents.MyAgent.training.tactical_situations import tactical_situations

        period = max(1, len(doctrine_names()) * max(1, len(tactical_situations())) * 2)
        for _ in range(period):
            roster = self._next_roster()
            key = self._matchup_key(roster, source)
            if key and key not in self._done_matchups:
                return roster
        return None

    def _apply_roster_env(self, source: str, checkpoint: str | None, version: str, roster: dict | None) -> dict:
        """両陣営のドクトリンと、分割保存用のラベルを決める。ロスター無しなら空。"""
        self._clear_roster_env()
        if roster is None:
            return {}
        from Agents.MyAgent.doctrines import get_doctrine

        def spec(name: str, source_name: str, viewpoint: str, opponent: str, policy: str) -> dict:
            item = get_doctrine(name)
            return {
                "source": source_name,
                "policy_version": policy,
                "viewpoint": viewpoint,
                "doctrine": name if viewpoint == "tactic" else "",
                "opponent_doctrine": opponent,
                "formation": item.formation if item is not None and viewpoint == "tactic" else "",
                "tactic": item.tactic if item is not None and viewpoint == "tactic" else "",
                "aggression": float(item.aggression) if item is not None and viewpoint == "tactic" else "",
            }

        if source == "selfplay" and checkpoint:
            from Agents.MyAgent.agent import ACTION_LEARNED_MODULES

            learner = roster["learner_color"]
            opponent = roster["opponent_color"]
            modules = ",".join(ACTION_LEARNED_MODULES)
            os.environ[f"MYAGENT_{learner.upper()}_CHECKPOINT"] = checkpoint
            # 収集中の学習側は全枠を載せる。本番の危険度ハイブリッド既定とは別で、
            # explore が macro/micro.net から log_prob を書くために必要。
            os.environ[f"MYAGENT_{learner.upper()}_LEARNED_MODULES"] = modules
            os.environ[f"MYAGENT_{opponent.upper()}_FORCE_RULE"] = "1"
            os.environ[f"MYAGENT_{opponent.upper()}_DOCTRINE"] = roster["doctrine"]
            return {
                learner: spec("", "selfplay", "counter", roster["doctrine"], version or "learner"),
                opponent: spec(
                    roster["doctrine"],
                    "rule",
                    "tactic",
                    "learner",
                    f"doctrine-{roster['doctrine']}",
                ),
            }
        os.environ["MYAGENT_RED_FORCE_RULE"] = "1"
        os.environ["MYAGENT_BLUE_FORCE_RULE"] = "1"
        os.environ["MYAGENT_RED_DOCTRINE"] = roster["red"]
        os.environ["MYAGENT_BLUE_DOCTRINE"] = roster["blue"]
        return {
            "Red": spec(roster["red"], "rule", "tactic", roster["blue"], f"doctrine-{roster['red']}"),
            "Blue": spec(roster["blue"], "rule", "tactic", roster["red"], f"doctrine-{roster['blue']}"),
        }

    def _roster_scenario(self, roster: dict, source: str) -> dict:
        import copy

        from Agents.MyAgent.training.tactical_init import (
            clear_opening_aggressiveness,
            scenario_for_doctrine,
            set_opening_aggressiveness,
        )
        from Agents.MyAgent.training.tactical_situations import situation_by_name

        clear_opening_aggressiveness()
        featured = situation_by_name(str(roster.get("situation") or ""))
        if featured is None:
            featured = scenario_for_doctrine(roster["doctrine"])
        featured = copy.deepcopy(featured)
        if source == "selfplay":
            set_opening_aggressiveness(featured, team=roster["opponent_color"])
        else:
            set_opening_aggressiveness(featured, team="Red")
            set_opening_aggressiveness(featured, team="Blue")
        return featured

    def _clear_roster_env(self) -> None:
        for key in (
            "MYAGENT_RECORD",
            "MYAGENT_FORCE_RULE",
            "MYAGENT_PHASE",
            "MYAGENT_CHECKPOINT",
            "MYAGENT_LEARNED_MODULES",
            "MYAGENT_DOCTRINE",
            "MYAGENT_VGE",
        ):
            os.environ.pop(key, None)
        for team in ("RED", "BLUE"):
            for suffix in ("DOCTRINE", "FORCE_RULE", "CHECKPOINT", "LEARNED_MODULES"):
                os.environ.pop(f"MYAGENT_{team}_{suffix}", None)

    def _arm_value_guided_exploration(self, scenario: dict | None) -> None:
        """マクロ局面の試合のうち約 40% で VGE を使う。オフポリシー初期配置なら約 80%。"""
        phase = self.config.phase
        if phase not in {"p5_macro", "p6_hindsight"}:
            os.environ.pop("MYAGENT_VGE", None)
            return
        offpolicy = str((scenario or {}).get("source") or "") == "offpolicy"
        probability = 0.8 if offpolicy else 0.4
        if np.random.random() < probability:
            os.environ["MYAGENT_VGE"] = "1"
        else:
            os.environ.pop("MYAGENT_VGE", None)

    def _sample_tactical_scenario(self) -> dict | None:
        if not uses_tactical_init(self.config.phase):
            clear_opening_aggressiveness()
            return None
        pool = TacticalPool.ensure(os.path.join(self.config.store_root, "tactical_pool.json"))
        scenario = pool.sample()
        set_opening_aggressiveness(scenario if scenario.get("fighters") else None)
        return scenario

    def _note(self, event: str, **metrics) -> None:
        """試合の開始と保存を、学習更新を待たずに collector/events.jsonl へ出す。"""
        try:
            self.events.log(self.config.phase, 0, event=event, **metrics)
            detail = " ".join(f"{key}={value}" for key, value in metrics.items())
            print(f"collector event={event} phase={self.config.phase} {detail}".rstrip(), flush=True)
        except Exception:
            return

    def _import_fight(self):
        from src.fight import Fight
        from src.utils import make_match_info
        from src.validator import BaseValidator

        return Fight, make_match_info, BaseValidator

    def _note_simulator_unavailable(self, exc: BaseException) -> None:
        message = f"{type(exc).__name__}: {exc}"
        now = time.time()
        if (
            getattr(self, "_sim_unavailable", None) == message
            and now - float(getattr(self, "_sim_unavailable_at", 0.0)) < 30.0
        ):
            return
        self._sim_unavailable = message
        self._sim_unavailable_at = now
        self._note("simulator_unavailable", error=message)

    def _learned_fights_ready(self) -> bool:
        from Agents.MyAgent.training.curriculum import LEARNED_FIGHT_PHASES, learned_fights_ready, load_curriculum

        state = load_curriculum(self.config.store_root)
        if state is not None:
            return learned_fights_ready(state)
        # 学習側が curriculum.json を書く前でも、開始位相がマクロなら自己対戦を始める。
        return self.config.phase in LEARNED_FIGHT_PHASES

    def _collect_scripted_micro(self) -> None:
        """P1–P4 はフル対戦の前に、行動が次状態へ効く短い軌道も積む。"""
        phase = self.config.phase
        if phase not in {"p1_micro", "p2_micro", "p3_micro", "p4_micro"}:
            return
        from Agents.MyAgent.architecture.test_dataflow import calm_frame
        from Agents.MyAgent.training.envs.missile_evasion import build_evasion_frames
        from Agents.MyAgent.training.envs.scripted_micro import mutate_frames_for_phase

        if phase == "p3_micro":
            frames = build_evasion_frames(length=6, seed=0)
        else:
            base = [calm_frame(time=0.0)]
            frames = mutate_frames_for_phase(base, phase)
            frames = frames + [calm_frame(time=float(index)) for index in range(1, 6)]
        self.collect_offline([frames])

    def run_forever(self, idle_sleep_s: float = 1.0) -> None:
        """Collector プロセスのメインループ。"""
        while True:
            if self.config.mode == "fight":
                written = self.collect_fight_once()
                if written is None:
                    time.sleep(max(idle_sleep_s, self.config.poll_checkpoint_s))
            else:
                time.sleep(idle_sleep_s)
