"""訓練時のみ使う確率的方策。推論ネットは決定的のまま。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Normal

from Agents.MyAgent.agent import MACRO_PERMIT_INDEX, MICRO_FLIGHT_INDICES, MICRO_LAUNCH_INDEX


@dataclass
class PolicySample:
    mean: torch.Tensor
    action: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor


class DiagonalGaussianHead(nn.Module):
    """連続次元はガウス、二値次元はベルヌーイ。使わない次元にはノイズを載せない。"""

    def __init__(
        self,
        action_dim: int,
        init_std: float = 0.2,
        binary_indices: tuple[int, ...] = (),
        active_indices: tuple[int, ...] | None = None,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.binary_indices = tuple(int(index) for index in binary_indices)
        if active_indices is None:
            self.active_indices = tuple(
                index for index in range(self.action_dim) if index not in self.binary_indices
            )
        else:
            self.active_indices = tuple(int(index) for index in active_indices)
        self.log_std = nn.Parameter(torch.full((self.action_dim,), float(np.log(init_std))))

    def _index(self, indices: tuple[int, ...], device) -> torch.Tensor:
        return torch.as_tensor(indices, dtype=torch.long, device=device)

    def dist(self, mean: torch.Tensor) -> Normal:
        if mean.dim() == 1:
            mean = mean.unsqueeze(0)
        active = self._index(self.active_indices, mean.device)
        log_std = self.log_std.clamp(float(np.log(0.05)), 0.0)
        std = log_std.index_select(0, active).exp().unsqueeze(0).expand(mean.shape[0], -1)
        center = mean.index_select(-1, active)
        return Normal(center, std)

    def _bernoulli(self, mean: torch.Tensor) -> Bernoulli | None:
        if not self.binary_indices:
            return None
        if mean.dim() == 1:
            mean = mean.unsqueeze(0)
        binary = self._index(self.binary_indices, mean.device)
        return Bernoulli(logits=mean.index_select(-1, binary))

    def sample(self, mean: torch.Tensor) -> PolicySample:
        flat = mean.dim() == 1
        if flat:
            mean = mean.unsqueeze(0)
        distribution = self.dist(mean)
        cont = distribution.rsample()
        active = self._index(self.active_indices, mean.device)
        action = mean.new_zeros(mean.shape).scatter(
            -1, active.view(1, -1).expand(mean.shape[0], -1), cont
        )
        log_prob = distribution.log_prob(cont).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        bernoulli = self._bernoulli(mean)
        if bernoulli is not None:
            drawn = bernoulli.sample()
            binary = self._index(self.binary_indices, mean.device)
            action = action.scatter(-1, binary.view(1, -1).expand(mean.shape[0], -1), drawn)
            log_prob = log_prob + bernoulli.log_prob(drawn).sum(dim=-1)
            entropy = entropy + bernoulli.entropy().sum(dim=-1)
        if flat:
            return PolicySample(
                mean=mean.reshape(-1),
                action=action.reshape(-1),
                log_prob=log_prob.reshape(-1),
                entropy=entropy.reshape(-1),
            )
        return PolicySample(mean=mean, action=action, log_prob=log_prob, entropy=entropy)

    def evaluate(self, mean: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if mean.dim() == 1:
            mean = mean.unsqueeze(0)
        if action.dim() == 1:
            action = action.unsqueeze(0)
        distribution = self.dist(mean)
        active = self._index(self.active_indices, action.device)
        chosen = action.index_select(-1, active)
        log_prob = distribution.log_prob(chosen).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        bernoulli = self._bernoulli(mean)
        if bernoulli is not None:
            binary = self._index(self.binary_indices, action.device)
            labels = (action.index_select(-1, binary) > 0).to(dtype=mean.dtype)
            log_prob = log_prob + bernoulli.log_prob(labels).sum(dim=-1)
            entropy = entropy + bernoulli.entropy().sum(dim=-1)
        return log_prob, entropy


class StochasticMicroPolicy(nn.Module):
    def __init__(self, micro_net: nn.Module, action_dim: int = 9, init_std: float = 0.2):
        super().__init__()
        self.net = micro_net
        flight = MICRO_FLIGHT_INDICES if action_dim > MICRO_LAUNCH_INDEX else tuple(range(max(action_dim - 1, 0)))
        binary = (MICRO_LAUNCH_INDEX,) if action_dim > MICRO_LAUNCH_INDEX else ()
        self.head = DiagonalGaussianHead(
            action_dim,
            init_std=init_std,
            binary_indices=binary,
            active_indices=flight,
        )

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
        binary = (MACRO_PERMIT_INDEX,) if action_dim > MACRO_PERMIT_INDEX else ()
        self.head = DiagonalGaussianHead(action_dim, init_std=init_std, binary_indices=binary)

    def mean(
        self,
        features: torch.Tensor,
        comms: torch.Tensor,
        comm_mask: torch.Tensor | None = None,
        entities: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # 推論・BCと同じくエンティティ列を通す。省略するとゼロ埋めになり分布がずれる。
        return self.net(
            features,
            comms,
            entities=entities,
            entity_mask=entity_mask,
            comm_mask=comm_mask,
        )

    def act(
        self,
        features: torch.Tensor,
        comms: torch.Tensor,
        entities: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
    ) -> PolicySample:
        return self.head.sample(self.mean(features, comms, entities=entities, entity_mask=entity_mask))

    def evaluate(
        self,
        features: torch.Tensor,
        comms: torch.Tensor,
        action: torch.Tensor,
        comm_mask: torch.Tensor | None = None,
        entities: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head.evaluate(
            self.mean(features, comms, comm_mask, entities=entities, entity_mask=entity_mask),
            action,
        )


def as_tensor(array, dtype=torch.float32, device=None) -> torch.Tensor:
    tensor = torch.as_tensor(np.asarray(array, dtype=np.float64), dtype=dtype)
    if device is not None and tensor.device != torch.device(device):
        tensor = tensor.to(device)
    return tensor
