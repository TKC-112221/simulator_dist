"""訓練時のみ使う確率的方策。推論ネットは決定的のまま。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


@dataclass
class PolicySample:
    mean: torch.Tensor
    action: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor


class DiagonalGaussianHead(nn.Module):
    """平均は既存ネット、log_std だけ学習する薄いラッパ。"""

    def __init__(self, action_dim: int, init_std: float = 0.2):
        super().__init__()
        self.log_std = nn.Parameter(torch.full((action_dim,), float(np.log(init_std))))

    def dist(self, mean: torch.Tensor) -> Normal:
        if mean.dim() == 1:
            mean = mean.unsqueeze(0)
        std = self.log_std.exp().clamp(1e-4, 1.0).expand_as(mean)
        return Normal(mean, std)

    def sample(self, mean: torch.Tensor) -> PolicySample:
        if mean.dim() == 1:
            mean = mean.unsqueeze(0)
        # tanh 空間は既に [-1,1]。そのままガウスを載せる
        distribution = self.dist(mean)
        action = distribution.rsample()
        log_prob = distribution.log_prob(action).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        return PolicySample(mean=mean.reshape(-1), action=action.reshape(-1), log_prob=log_prob.reshape(-1), entropy=entropy.reshape(-1))

    def evaluate(self, mean: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if mean.dim() == 1:
            mean = mean.unsqueeze(0)
        if action.dim() == 1:
            action = action.unsqueeze(0)
        distribution = self.dist(mean)
        log_prob = distribution.log_prob(action).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        return log_prob, entropy


class StochasticMicroPolicy(nn.Module):
    def __init__(self, micro_net: nn.Module, action_dim: int = 9, init_std: float = 0.2):
        super().__init__()
        self.net = micro_net
        self.head = DiagonalGaussianHead(action_dim, init_std=init_std)

    def mean(
        self,
        features: torch.Tensor,
        history_seq: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.net(features, history_seq, lengths)

    def act(self, features: torch.Tensor, history_seq: torch.Tensor | None = None) -> PolicySample:
        return self.head.sample(self.mean(features, history_seq))

    def evaluate(
        self,
        features: torch.Tensor,
        action: torch.Tensor,
        history_seq: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head.evaluate(self.mean(features, history_seq, lengths), action)


class StochasticMacroPolicy(nn.Module):
    def __init__(self, macro_net: nn.Module, action_dim: int = 24, init_std: float = 0.15):
        super().__init__()
        self.net = macro_net
        self.head = DiagonalGaussianHead(action_dim, init_std=init_std)

    def mean(
        self,
        features: torch.Tensor,
        comms: torch.Tensor,
        comm_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.net(features, comms, comm_mask=comm_mask)

    def act(self, features: torch.Tensor, comms: torch.Tensor) -> PolicySample:
        return self.head.sample(self.mean(features, comms))

    def evaluate(
        self,
        features: torch.Tensor,
        comms: torch.Tensor,
        action: torch.Tensor,
        comm_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head.evaluate(self.mean(features, comms, comm_mask), action)


def as_tensor(array, dtype=torch.float32, device=None) -> torch.Tensor:
    tensor = torch.as_tensor(np.asarray(array, dtype=np.float64), dtype=dtype)
    if device is not None and tensor.device != torch.device(device):
        tensor = tensor.to(device)
    return tensor
