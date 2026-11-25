"""Raw-action workspace/readout source, independent of the legacy C/D builders."""

from __future__ import annotations

from numbers import Integral
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .action_source_token_query import TokenQueryObservationActionSource, _sinusoidal_2d
from .wan_video_dit import CrossAttention


class ResidualTemporalSourceHead(nn.Module):
    """Length-preserving temporal refinement with per-timestep normalization.

    Invalid positions retain their input but cannot contribute to valid residual
    updates. This isolates hidden features, not the downstream action field.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, features: torch.Tensor, action_is_pad: Optional[torch.Tensor] = None):
        if features.ndim != 3:
            raise ValueError("Temporal source features must be [B,T,D].")
        invalid = None
        if action_is_pad is not None:
            if action_is_pad.dtype != torch.bool or action_is_pad.shape != features.shape[:2]:
                raise ValueError("action_is_pad must be boolean [B,T] matching source features.")
            invalid = action_is_pad.to(device=features.device).unsqueeze(-1)

        def mask(values):
            return values if invalid is None else values.masked_fill(invalid, 0.0)

        # Mask after activation too: learned norm/conv biases must not reintroduce
        # invalid features into the next temporal convolution.
        hidden = mask(F.silu(self.norm1(features)))
        hidden = self.conv1(hidden.transpose(1, 2)).transpose(1, 2)
        hidden = mask(F.silu(self.norm2(hidden)))
        residual = self.conv2(hidden.transpose(1, 2)).transpose(1, 2)
        return features + mask(residual)


class WorkspaceRawActionSource(TokenQueryObservationActionSource):
    """Fuse unordered slots, then read a fixed raw-action horizon from them.

    Inherit unchanged observation projections and fusion modules, not the old
    query construction. The old shared seed is removed, as in the D builder.
    New-only initialization uses isolated CPU RNG streams.
    """

    builder_type = "token_query_workspace_v1"
    source_builder_version = 1
    fusion_order = (
        "workspace_self_attention",
        "language_proprio_cross_attention",
        "visual_cross_attention",
        "workspace_ffn",
        "temporal_query_attention_readout",
        "pointwise_readout_ffn",
        "optional_residual_temporal_head",
    )

    def __init__(
        self,
        *,
        latent_dim: int,
        text_dim: int,
        action_dim: int,
        proprio_dim: Optional[int] = None,
        d_model: int = 512,
        num_heads: int = 8,
        head_dim: int = 64,
        num_layers: int = 4,
        ffn_dim: int = 2048,
        num_internal_queries: int = 16,
        output_tokens: int = 32,
        temporal_head_type: str = "none",
        dropout: float = 0.0,
        source_init_seed: int = 0,
    ):
        dimensions = dict(latent_dim=latent_dim, text_dim=text_dim, action_dim=action_dim,
                          d_model=d_model, num_heads=num_heads, head_dim=head_dim,
                          num_layers=num_layers, ffn_dim=ffn_dim,
                          num_internal_queries=num_internal_queries, output_tokens=output_tokens)
        if proprio_dim is not None:
            dimensions["proprio_dim"] = proprio_dim
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v <= 0
               for v in dimensions.values()):
            raise ValueError(f"Workspace source dimensions must be positive integers: {dimensions}.")
        if num_internal_queries < 2:
            raise ValueError("num_internal_queries must be at least two.")
        if temporal_head_type not in {"none", "residual_conv_v1"}:
            raise ValueError("temporal_head_type must be 'none' or 'residual_conv_v1'.")
        super().__init__(
            latent_dim=latent_dim, text_dim=text_dim, action_dim=action_dim,
            proprio_dim=proprio_dim, d_model=d_model, num_heads=num_heads,
            head_dim=head_dim, num_layers=num_layers, ffn_dim=ffn_dim,
            dropout=dropout, enable_query_self_attention=True, source_init_seed=source_init_seed,
        )
        del self.query_seed
        self.num_internal_queries = int(num_internal_queries)
        self.output_tokens = int(output_tokens)
        self.temporal_head_type = temporal_head_type
        self.supports_action_padding = temporal_head_type != "none"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.source_init_seed + 1_000_003)
            self.workspace_slots = nn.Parameter(torch.empty(1, self.num_internal_queries, self.d_model))
            self.readout_queries = nn.Parameter(torch.empty(1, self.output_tokens, self.d_model))
            self.readout_query_norm = nn.LayerNorm(self.d_model)
            self.readout_memory_norm = nn.LayerNorm(self.d_model)
            self.readout_attention = CrossAttention(self.d_model, self.head_dim, self.num_heads)
            self.readout_ffn_norm = nn.LayerNorm(self.d_model)
            self.readout_ffn = nn.Sequential(
                nn.Linear(self.d_model, self.ffn_dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(self.ffn_dim, self.d_model),
            )
            nn.init.normal_(self.workspace_slots, mean=0.0, std=0.02)
            nn.init.normal_(self.readout_queries, mean=0.0, std=0.02)
        # Toggling the temporal head cannot change workspace/readout parameters.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.source_init_seed + 2_000_003)
            self.temporal_head = (
                ResidualTemporalSourceHead(self.d_model)
                if self.supports_action_padding else None
            )

    def readout_from_workspace(
        self, workspace: torch.Tensor, *, action_is_pad: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if workspace.ndim != 3 or workspace.shape[1:] != (self.num_internal_queries, self.d_model):
            raise ValueError("workspace must be [B,num_internal_queries,d_model].")
        if action_is_pad is not None and (
            action_is_pad.dtype != torch.bool
            or action_is_pad.shape != (workspace.shape[0], self.output_tokens)
        ):
            raise ValueError("action_is_pad must be boolean [B,output_tokens].")
        readout = self.readout_queries.to(device=workspace.device, dtype=workspace.dtype).expand(
            workspace.shape[0], -1, -1
        )
        readout = readout + self.readout_attention(
            self.readout_query_norm(readout), self.readout_memory_norm(workspace)
        )
        readout = readout + self.readout_ffn(self.readout_ffn_norm(readout))
        if self.temporal_head is not None:
            readout = self.temporal_head(readout, action_is_pad=action_is_pad)
        return self.output_projection(self.output_norm(readout))

    def forward(
        self, *, first_frame_latents: torch.Tensor, text_context: torch.Tensor,
        text_context_mask: torch.Tensor, action_horizon: int,
        current_proprio: Optional[torch.Tensor] = None,
        collect_diagnostics: bool = False,
        action_is_pad: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if action_horizon != self.output_tokens:
            raise ValueError(
                f"action_horizon must equal configured output_tokens={self.output_tokens}, "
                f"got {action_horizon}."
            )
        if first_frame_latents.ndim != 5 or first_frame_latents.shape[2] != 1:
            raise ValueError(
                "`first_frame_latents` must contain exactly the current frame as [B,C,1,H,W]; "
                f"got {tuple(first_frame_latents.shape)}."
            )
        if first_frame_latents.shape[1] != self.latent_dim:
            raise ValueError(f"Expected {self.latent_dim} latent channels, got {first_frame_latents.shape[1]}.")
        if text_context.ndim != 3 or text_context_mask.ndim != 2:
            raise ValueError("text_context/text_context_mask must be [B,L,D]/[B,L].")
        if text_context.shape[:2] != text_context_mask.shape:
            raise ValueError("Text context and mask batch/sequence dimensions must match.")
        if text_context.shape[-1] != self.text_dim:
            raise ValueError(f"Expected text width {self.text_dim}, got {text_context.shape[-1]}.")
        batch_size = int(first_frame_latents.shape[0])
        if text_context.shape[0] != batch_size:
            raise ValueError("Text and latent batch sizes must match.")
        if int(action_horizon) <= 0:
            raise ValueError("action_horizon must be positive.")

        visual_grid = self.visual_stem(first_frame_latents[:, :, 0])
        _, _, height, width = visual_grid.shape
        visual_tokens = visual_grid.flatten(2).transpose(1, 2)
        visual_tokens = (
            visual_tokens
            + _sinusoidal_2d(
                height, width, self.d_model,
                device=visual_tokens.device, dtype=visual_tokens.dtype,
            )
            + self.visual_type_embedding.to(device=visual_tokens.device, dtype=visual_tokens.dtype)
        )

        language_tokens = self.text_projection(text_context)
        language_tokens = language_tokens + self.language_type_embedding.to(
            device=language_tokens.device, dtype=language_tokens.dtype
        )
        semantic_tokens = [language_tokens]
        semantic_valid = [text_context_mask.to(device=text_context.device, dtype=torch.bool)]
        if self.proprio_projection is not None:
            if current_proprio is None:
                raise ValueError("current_proprio is required for the configured proprio token.")
            if current_proprio.ndim != 2 or current_proprio.shape != (batch_size, self.proprio_dim):
                raise ValueError(
                    f"current_proprio must be {(batch_size, self.proprio_dim)}, got {tuple(current_proprio.shape)}."
                )
            proprio_token = self.proprio_projection(current_proprio).unsqueeze(1)
            proprio_token = proprio_token + self.proprio_type_embedding.to(
                device=proprio_token.device, dtype=proprio_token.dtype
            )
            semantic_tokens.append(proprio_token)
            semantic_valid.append(torch.ones(batch_size, 1, device=text_context.device, dtype=torch.bool))
        elif current_proprio is not None:
            raise ValueError("current_proprio was provided but proprio_dim is not configured.")
        semantic_memory = torch.cat(semantic_tokens, dim=1)
        semantic_mask = torch.cat(semantic_valid, dim=1)[:, None, None, :]

        workspace = self.workspace_slots.to(device=visual_tokens.device, dtype=visual_tokens.dtype).expand(
            batch_size, -1, -1
        )
        block_diagnostics: dict[str, torch.Tensor] = {}
        if collect_diagnostics:
            block_diagnostics["visual_token_norm"] = visual_tokens.detach().float().norm(dim=-1).mean()
            block_diagnostics["language_token_norm"] = language_tokens.detach().float().norm(dim=-1).mean()
            if self.proprio_projection is not None:
                block_diagnostics["proprio_token_norm"] = proprio_token.detach().float().norm(dim=-1).mean()
        for index, block in enumerate(self.blocks):
            workspace, diagnostics = block(
                workspace, semantic_memory=semantic_memory, semantic_mask=semantic_mask,
                visual_memory=visual_tokens, collect_diagnostics=collect_diagnostics,
            )
            for name, value in diagnostics.items():
                block_diagnostics[f"block_{index}_{name}"] = value
        source = self.readout_from_workspace(workspace, action_is_pad=action_is_pad)
        if collect_diagnostics:
            block_diagnostics["workspace_norm"] = workspace.detach().float().norm(dim=-1).mean()
            block_diagnostics["readout_source_norm"] = source.detach().float().norm(dim=-1).mean()
        self._last_diagnostics = block_diagnostics if collect_diagnostics else {}
        return source
