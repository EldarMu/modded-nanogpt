from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ScratchpadConfig:
    scratch_enabled: bool = True
    scratch_dim_per_head: int = 64
    scratch_lambda_warmup_steps: int = 100
    scratch_lambda_max: float = 1.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return x * rms * self.gamma


class DecayWriter(nn.Module):
    def __init__(self, num_heads: int, scratch_dim_per_head: int):
        super().__init__()
        self.norm = RMSNorm(scratch_dim_per_head)
        self.keep_logit = nn.Parameter(torch.full((num_heads, 1), 3.0))
        self.add_logit = nn.Parameter(torch.full((num_heads, 1), -2.0))

    def forward(self, scratch_in: torch.Tensor, scratch_mid: torch.Tensor) -> torch.Tensor:
        keep_gate = torch.sigmoid(self.keep_logit).view(1, -1, 1, 1)
        add_gate = torch.sigmoid(self.add_logit).view(1, -1, 1, 1)
        normalized_mid = self.norm(scratch_mid)
        return keep_gate * scratch_in + add_gate * normalized_mid


def get_lambda_s(it: int, warmup_steps: int = 100, max_lambda: float = 1.0) -> float:
    if it < warmup_steps:
        return max_lambda * (it + 1) / warmup_steps
    return max_lambda
