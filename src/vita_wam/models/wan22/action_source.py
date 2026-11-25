"""Observation-derived action flow sources for FastWAM."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class ObservationActionSource(nn.Module):
    """Build normalized-space source actions from the current observation.

    This is intentionally a source-only module: it consumes a frozen first-frame
    VAE latent plus language/proprio conditioning and emits an action tensor in
    the same normalized action space used by the action expert. It is not a VITA
    latent action autoencoder/decoder.
    """

    def __init__(
        self,
        *,
        latent_dim: int,
        text_dim: int,
        action_dim: int,
        proprio_dim: Optional[int] = None,
        hidden_dim: int = 256,
        position_dim: int = 32,
    ):
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("`latent_dim` must be positive.")
        if text_dim <= 0:
            raise ValueError("`text_dim` must be positive.")
        if action_dim <= 0:
            raise ValueError("`action_dim` must be positive.")
        if position_dim <= 0 or position_dim % 2 != 0:
            raise ValueError("`position_dim` must be a positive even integer.")

        self.latent_dim = int(latent_dim)
        self.text_dim = int(text_dim)
        self.action_dim = int(action_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        self.hidden_dim = int(hidden_dim)
        self.position_dim = int(position_dim)

        self.latent_encoder = nn.Sequential(
            nn.Conv2d(self.latent_dim, self.hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(self.text_dim),
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.proprio_proj = (
            nn.Sequential(
                nn.LayerNorm(self.proprio_dim),
                nn.Linear(self.proprio_dim, self.hidden_dim),
                nn.SiLU(),
            )
            if self.proprio_dim is not None
            else None
        )
        fusion_dim = self.hidden_dim * (3 if self.proprio_proj is not None else 2)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(self.hidden_dim + self.position_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.action_dim),
        )

    def _masked_text_mean(self, text_context: torch.Tensor, text_context_mask: torch.Tensor) -> torch.Tensor:
        if text_context.ndim != 3 or text_context_mask.ndim != 2:
            raise ValueError(
                "`text_context/text_context_mask` must be [B,L,D]/[B,L], "
                f"got {tuple(text_context.shape)} and {tuple(text_context_mask.shape)}"
            )
        if text_context.shape[:2] != text_context_mask.shape:
            raise ValueError("Text context and mask batch/sequence dimensions must match.")
        mask = text_context_mask.to(device=text_context.device, dtype=text_context.dtype).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return (text_context * mask).sum(dim=1) / denom

    def _position_features(
        self,
        *,
        batch_size: int,
        action_horizon: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if action_horizon <= 0:
            raise ValueError("`action_horizon` must be positive.")
        pos = torch.linspace(0.0, 1.0, action_horizon, device=device, dtype=dtype)
        half = self.position_dim // 2
        freq = torch.exp(
            torch.arange(half, device=device, dtype=dtype)
            * (-math.log(10000.0) / max(half - 1, 1))
        )
        angles = pos[:, None] * freq[None, :]
        features = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return features.unsqueeze(0).expand(batch_size, -1, -1)

    def forward(
        self,
        *,
        first_frame_latents: torch.Tensor,
        text_context: torch.Tensor,
        text_context_mask: torch.Tensor,
        action_horizon: int,
        current_proprio: Optional[torch.Tensor] = None,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        del collect_diagnostics  # Uniform source interface; legacy has no diagnostics.
        if first_frame_latents.ndim != 5 or first_frame_latents.shape[2] != 1:
            raise ValueError(
                "`first_frame_latents` must be [B,C,1,H,W]; "
                f"got {tuple(first_frame_latents.shape)}"
            )
        if first_frame_latents.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latent channel dim {self.latent_dim}, got {first_frame_latents.shape[1]}."
            )
        if text_context.shape[-1] != self.text_dim:
            raise ValueError(f"Expected text context dim {self.text_dim}, got {text_context.shape[-1]}.")
        batch_size = int(first_frame_latents.shape[0])
        if text_context.shape[0] != batch_size or text_context_mask.shape[0] != batch_size:
            raise ValueError("Text context batch size must match first-frame latent batch size.")

        latent_feat = self.latent_encoder(first_frame_latents[:, :, 0])
        text_feat = self.text_proj(self._masked_text_mean(text_context, text_context_mask))
        features = [latent_feat, text_feat]
        if self.proprio_proj is not None:
            if current_proprio is None:
                raise ValueError(
                    "`current_proprio` is required because this ObservationActionSource "
                    "was configured with proprio_dim."
                )
            if current_proprio.ndim != 2 or current_proprio.shape != (batch_size, self.proprio_dim):
                raise ValueError(
                    "`current_proprio` must be [B,D] with D="
                    f"{self.proprio_dim}, got {tuple(current_proprio.shape)}"
                )
            features.append(self.proprio_proj(current_proprio.to(device=first_frame_latents.device, dtype=first_frame_latents.dtype)))
        elif current_proprio is not None:
            raise ValueError("`current_proprio` was provided but this source builder has proprio_dim=None.")

        global_feat = self.fusion(torch.cat(features, dim=-1))
        pos_feat = self._position_features(
            batch_size=batch_size,
            action_horizon=int(action_horizon),
            device=global_feat.device,
            dtype=global_feat.dtype,
        )
        expanded = global_feat.unsqueeze(1).expand(-1, int(action_horizon), -1)
        return self.head(torch.cat([expanded, pos_feat], dim=-1))
