"""Single-step causal residual refinement for frozen-FSQ 52D motion."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class CausalConv1d(nn.Conv1d):
    def forward(self, value: Tensor) -> Tensor:
        left = self.dilation[0] * (self.kernel_size[0] - 1)
        return super().forward(F.pad(value, (left, 0)))


class CausalResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.depthwise = CausalConv1d(
            channels, channels, kernel_size=3, dilation=dilation, groups=channels
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, value: Tensor) -> Tensor:
        update = self.pointwise(F.silu(self.depthwise(F.silu(self.norm(value)))))
        return value + update


class CausalMotionRefiner(nn.Module):
    """Predict a bounded residual without reading future decoded motion."""

    def __init__(
        self,
        motion_dim: int = 52,
        hubert_dim: int = 768,
        prosody_dim: int = 4,
        qwen_dim: int = 896,
        hidden_size: int = 256,
        dilations: Sequence[int] = (1, 2, 4, 8, 1, 2),
    ) -> None:
        super().__init__()
        if motion_dim != 52:
            raise ValueError("the current refiner is intentionally 52D-only")
        self.motion_dim = int(motion_dim)
        self.hubert_dim = int(hubert_dim)
        self.prosody_dim = int(prosody_dim)
        self.qwen_dim = int(qwen_dim)
        self.input_projection = nn.Conv1d(
            motion_dim + hubert_dim + prosody_dim + qwen_dim, hidden_size, 1
        )
        self.blocks = nn.ModuleList(
            [CausalResidualBlock(hidden_size, int(dilation)) for dilation in dilations]
        )
        self.output = nn.Conv1d(hidden_size, motion_dim, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        decoded_motion: Tensor,
        hubert_feature: Tensor,
        prosody: Tensor,
        qwen_hidden: Tensor,
    ) -> Tensor:
        expected = decoded_motion.shape[:2]
        fields = {
            "decoded_motion": (decoded_motion, self.motion_dim),
            "hubert_feature": (hubert_feature, self.hubert_dim),
            "prosody": (prosody, self.prosody_dim),
            "qwen_hidden": (qwen_hidden, self.qwen_dim),
        }
        for name, (value, width) in fields.items():
            if value.ndim != 3 or value.shape[:2] != expected or value.size(-1) != width:
                raise ValueError(f"{name} must be [B,T,{width}]")
        value = torch.cat([decoded_motion, hubert_feature, prosody, qwen_hidden], dim=-1)
        value = self.input_projection(value.transpose(1, 2))
        for block in self.blocks:
            value = block(value)
        residual = self.output(F.silu(value)).transpose(1, 2)
        return (decoded_motion + residual).clamp(0.0, 1.0)

    @staticmethod
    def losses(prediction: Tensor, target: Tensor) -> Dict[str, Tensor]:
        if prediction.shape != target.shape or prediction.ndim != 3 or prediction.size(-1) != 52:
            raise ValueError("prediction and target must both be [B,T,52]")
        huber = F.smooth_l1_loss(prediction, target)
        velocity = (
            F.l1_loss(prediction[:, 1:] - prediction[:, :-1], target[:, 1:] - target[:, :-1])
            if prediction.size(1) > 1 else prediction.sum() * 0.0
        )
        acceleration = (
            F.l1_loss(
                prediction[:, 2:] - 2 * prediction[:, 1:-1] + prediction[:, :-2],
                target[:, 2:] - 2 * target[:, 1:-1] + target[:, :-2],
            )
            if prediction.size(1) > 2 else prediction.sum() * 0.0
        )
        range_loss = (F.relu(-prediction) + F.relu(prediction - 1.0)).mean()
        total = huber + 0.5 * velocity + 0.25 * acceleration + 0.1 * range_loss
        return {
            "loss": total,
            "huber": huber,
            "velocity": velocity,
            "acceleration": acceleration,
            "range": range_loss,
        }
