"""Small LoRA implementation used by the local duplex training path."""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence

from torch import Tensor, nn


class LoRALinear(nn.Module):
    """Freeze an existing linear layer and add a trainable low-rank update."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout)
        self.active = True
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, inputs: Tensor) -> Tensor:
        if not self.active:
            return self.base(inputs)
        return self.base(inputs) + self.lora_b(self.lora_a(self.dropout(inputs))) * self.scaling


DEFAULT_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def inject_lora(
    module: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    target_names: Sequence[str] = DEFAULT_TARGETS,
) -> List[str]:
    """Replace matching descendant linear layers and return their full names."""

    replaced: List[str] = []

    def visit(parent: nn.Module, prefix: str) -> None:
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, LoRALinear):
                continue
            if isinstance(child, nn.Linear) and name in target_names:
                setattr(
                    parent,
                    name,
                    LoRALinear(
                        child,
                        rank=rank,
                        alpha=alpha,
                        dropout=dropout,
                    ),
                )
                replaced.append(full_name)
            else:
                visit(child, full_name)

    visit(module, "")
    return replaced
