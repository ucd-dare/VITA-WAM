"""Temporal action decoder for the single-token latent-action interface.

This module is intentionally independent from the historical MLP decoder. It
keeps the public ``[B, 1, latent_dim] -> [B, horizon, action_dim]`` contract,
but constructs the action chunk coarse-to-fine with temporal convolutions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


TEMPORAL_UPSAMPLE_DECODER_V1 = "temporal_upsample_v1"


def _group_count(channels: int, requested_groups: int) -> int:
    """Return the largest valid GroupNorm group count up to the request."""
    return math.gcd(int(channels), int(requested_groups))


class TemporalResidualBlock(nn.Module):
    """Pre-norm residual block over a channel-first temporal sequence."""

    def __init__(self, channels: int, *, norm_groups: int):
        super().__init__()
        groups = _group_count(channels, norm_groups)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(F.silu(self.norm1(x)))
        x = self.conv2(F.silu(self.norm2(x)))
        return residual + x


class TemporalUpsampleBlock(nn.Module):
    """Double temporal resolution, project channels, then refine locally."""

    def __init__(self, in_channels: int, out_channels: int, *, norm_groups: int):
        super().__init__()
        self.channel_projection = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )
        self.residual = TemporalResidualBlock(
            out_channels,
            norm_groups=norm_groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="linear", align_corners=False)
        return self.residual(self.channel_projection(x))


class TemporalUpsampleActionDecoder(nn.Module):
    """Decode one global action latent through a temporal coarse-to-fine path.

    ``channels`` describes the hidden width at the seed resolution followed by
    the width after each 2x upsampling stage. Consequently its length must be
    ``1 + log2(pred_horizon / seed_length)``.
    """

    architecture_type = TEMPORAL_UPSAMPLE_DECODER_V1

    def __init__(
        self,
        *,
        pred_horizon: int,
        action_dim: int,
        latent_dim: int,
        seed_length: int,
        channels: Sequence[int],
        norm_groups: int = 8,
    ):
        super().__init__()
        for name, value in {
            "pred_horizon": pred_horizon,
            "action_dim": action_dim,
            "latent_dim": latent_dim,
            "seed_length": seed_length,
            "norm_groups": norm_groups,
        }.items():
            if int(value) <= 0:
                raise ValueError(f"`{name}` must be positive, got {value}.")

        self.pred_horizon = int(pred_horizon)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.seed_length = int(seed_length)
        self.channels = tuple(int(channel) for channel in channels)
        self.norm_groups = int(norm_groups)

        if not self.channels or any(channel <= 0 for channel in self.channels):
            raise ValueError(
                "`channels` must contain positive hidden widths, got "
                f"{list(channels)}."
            )
        if self.pred_horizon % self.seed_length != 0:
            raise ValueError(
                "`pred_horizon` must be divisible by `seed_length`, got "
                f"{self.pred_horizon} and {self.seed_length}."
            )
        upsample_ratio = self.pred_horizon // self.seed_length
        if upsample_ratio & (upsample_ratio - 1):
            raise ValueError(
                "`pred_horizon / seed_length` must be a power of two, got "
                f"{upsample_ratio}."
            )
        num_upsample_stages = upsample_ratio.bit_length() - 1
        expected_channels = num_upsample_stages + 1
        if len(self.channels) != expected_channels:
            raise ValueError(
                "`channels` must provide one seed width plus one width per "
                f"upsampling stage; expected {expected_channels}, got "
                f"{len(self.channels)} ({list(self.channels)})."
            )

        self.input_projection = nn.Linear(
            self.latent_dim,
            self.channels[0] * self.seed_length,
        )
        self.seed_refinement = TemporalResidualBlock(
            self.channels[0],
            norm_groups=self.norm_groups,
        )
        self.upsample_blocks = nn.ModuleList(
            TemporalUpsampleBlock(
                in_channels,
                out_channels,
                norm_groups=self.norm_groups,
            )
            for in_channels, out_channels in zip(self.channels, self.channels[1:])
        )
        output_groups = _group_count(self.channels[-1], self.norm_groups)
        self.output_norm = nn.GroupNorm(output_groups, self.channels[-1])
        self.output_projection = nn.Conv1d(
            self.channels[-1],
            self.action_dim,
            kernel_size=1,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def config_dict(self) -> dict[str, object]:
        return {
            "seed_length": self.seed_length,
            "channels": list(self.channels),
            "norm_groups": self.norm_groups,
        }

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        if latents.ndim == 3:
            if latents.shape[1] != 1:
                raise ValueError(
                    "Temporal action decoder requires exactly one latent token, "
                    f"got {tuple(latents.shape)}."
                )
            latents = latents[:, 0]
        if latents.ndim != 2 or latents.shape[1] != self.latent_dim:
            raise ValueError(
                f"`latents` must be [B,{self.latent_dim}] or [B,1,{self.latent_dim}], "
                f"got {tuple(latents.shape)}."
            )

        batch_size = int(latents.shape[0])
        x = self.input_projection(latents)
        x = x.view(batch_size, self.channels[0], self.seed_length)
        x = self.seed_refinement(x)
        for block in self.upsample_blocks:
            x = block(x)
        if x.shape[-1] != self.pred_horizon:
            raise RuntimeError(
                "Temporal decoder produced an invalid horizon: "
                f"{x.shape[-1]} vs {self.pred_horizon}."
            )
        actions = self.output_projection(F.silu(self.output_norm(x)))
        return actions.transpose(1, 2).contiguous()
