# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from abc import ABC
from typing import Optional, Tuple

import torch
from flow_matching.loss import MixturePathGeneralizedKL, EditLoss
from flow_matching.path import MixtureDiscreteProbPath, ProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from torch import Tensor
from torch.nn.modules.loss import _Loss
import torch.nn.functional as F

class SourceDistribution(ABC):
    def __init__(
        self,
    ) -> None:
        ...

    def sample(self, tensor_size: Tuple[int, ...], device: torch.device) -> Tensor:
        ...

    def sample_like(self, tensor_like: Tensor) -> Tensor:
        ...


class MaskedSourceDistribution(SourceDistribution):
    def __init__(self, mask_token: int) -> None:
        self.mask_token = mask_token

    @property
    def masked(self) -> bool:
        return True

    def sample(self, tensor_size: Tuple[int, ...], device: torch.device) -> Tensor:
        return torch.zeros(tensor_size, device=device).fill_(self.mask_token).long()

    def sample_like(self, tensor_like: Tensor) -> Tensor:
        return torch.zeros_like(tensor_like).fill_(self.mask_token).long()


class UniformSourceDistribution(SourceDistribution):
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    @property
    def masked(self) -> bool:
        return False

    def sample(self, tensor_size: Tuple[int, ...], device: torch.device) -> Tensor:
        return torch.randint(size=tensor_size, high=self.vocab_size, device=device)

    def sample_like(self, tensor_like: Tensor) -> Tensor:
        return torch.randint_like(tensor_like, high=self.vocab_size)

class DeltaSourceDistribution(SourceDistribution):
    def __init__(self, epsilon_token: int, pad_token: int) -> None:
        self.epsilon_token = epsilon_token
        self.pad_token = pad_token

    @property
    def masked(self) -> bool:
        return False

    def sample(self, tensor_size: Tuple[int, ...], device: torch.device) -> Tensor:
        return torch.zeros(tensor_size, device=device).fill_(self.epsilon_token).long()

    def sample_like(self, tensor_like: Tensor) -> Tensor:
        c = torch.zeros(tensor_like.size(0), device=tensor_like.device).uniform_(0, 1)
        c = (c**3) * tensor_like.size(1) # Proportion of conditioning tokens, mask the rest
        range = torch.arange(tensor_like.size(1), device=tensor_like.device)
        result = torch.where(range >= c.unsqueeze(1), self.epsilon_token, tensor_like)
        return result
    
    def strip_epsilon_tokens(self, z_t: Tensor) -> Tuple[Tensor, Tensor]:
        # remove all epsilon tokens from z_t
        # pad all sequences to the max length in the batch
        keep = [seq[seq != self.epsilon_token] for seq in z_t]
        lens = (z_t != self.epsilon_token).sum(dim=1)
        max_len = max(lens)
        padded = [F.pad(seq, (0, max_len - len(seq)), value=self.pad_token) for seq in keep]
        mask = torch.arange(max_len, device=z_t.device).unsqueeze(0) < lens.unsqueeze(-1)
        return torch.stack(padded, dim=0), mask
    
def get_path(scheduler_type: str, exponent: Optional[float] = None) -> ProbPath:
    if scheduler_type == "polynomial":
        scheduler = PolynomialConvexScheduler(n=exponent)
    else:
        raise ValueError(f"{scheduler_type} is not supported")

    return MixtureDiscreteProbPath(scheduler=scheduler)


def get_source_distribution(
    source_distribution: str, vocab_size: int
) -> SourceDistribution:
    if source_distribution == "mask":
        return MaskedSourceDistribution(mask_token=vocab_size)
    elif source_distribution == "uniform":
        return UniformSourceDistribution(vocab_size=vocab_size)
    elif source_distribution == "delta":
        return DeltaSourceDistribution(epsilon_token=-1, pad_token=0)
    else:
        raise ValueError(f"{source_distribution} is not supported")


def get_loss_function(loss_function: str, path: Optional[ProbPath] = None) -> _Loss:
    if loss_function == "cross_entropy":
        return torch.nn.CrossEntropyLoss()
    elif loss_function == "generalized_kl":
        assert path is not None

        return MixturePathGeneralizedKL(path=path)
    elif loss_function == "edit":
        return EditLoss()
    else:
        raise ValueError(f"{loss_function} is not supported")
