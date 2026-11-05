"""学習ループと記録。推論用 agent.py からは分離する。"""

from .bc import BehaviorCloningTrainer, collect_bc_episode_with_features
from .collector import CollectorConfig, EpisodeCollector
from .curriculum import CurriculumState, FREEZE_MAP, MAIN_PHASES
from .learner_worker import LearnerConfig, LearnerWorker
from .loop import TrainConfig, TrainingLoop
from .recording import MetricsLogger, TrajectoryBuffer, record_dual_step, summarize_episode
from .rewards import MicroRewardInputs, MicroRewardWeights, micro_reward
from .shared_buffer import SharedReplayStore

__all__ = [
    "BehaviorCloningTrainer",
    "CollectorConfig",
    "CurriculumState",
    "EpisodeCollector",
    "FREEZE_MAP",
    "LearnerConfig",
    "LearnerWorker",
    "MAIN_PHASES",
    "MetricsLogger",
    "MicroRewardInputs",
    "MicroRewardWeights",
    "SharedReplayStore",
    "TrainConfig",
    "TrainingLoop",
    "TrajectoryBuffer",
    "collect_bc_episode_with_features",
    "micro_reward",
    "record_dual_step",
    "summarize_episode",
]
