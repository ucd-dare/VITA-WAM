"""Token-query observation-derived action sources for FastWAM."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from .wan_video_dit import CrossAttention


def _sinusoidal_1d(length: int, width: int, *, device, dtype) -> torch.Tensor:
    if length <= 0:
        raise ValueError(f"Position length must be positive, got {length}.")
    if width <= 0 or width % 2:
        raise ValueError(f"1-D sinusoidal width must be positive and even, got {width}.")
    position = torch.linspace(0.0, 1.0, length, device=device, dtype=torch.float32)
    half = width // 2
    frequency = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / max(half - 1, 1))
    )
    angle = position[:, None] * frequency[None, :]
    return torch.cat((torch.sin(angle), torch.cos(angle)), dim=-1).to(dtype=dtype)


def _sinusoidal_2d(height: int, width: int, embedding_dim: int, *, device, dtype) -> torch.Tensor:
    if height <= 0 or width <= 0:
        raise ValueError(f"Spatial dimensions must be positive, got {(height, width)}.")
    if embedding_dim <= 0 or embedding_dim % 4:
        raise ValueError(
            f"2-D sinusoidal embedding width must be positive and divisible by four, got {embedding_dim}."
        )
    axis_dim = embedding_dim // 2
    frequency_count = axis_dim // 2
    frequency = torch.exp(
        torch.arange(frequency_count, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / max(frequency_count - 1, 1))
    )
    y = torch.arange(height, device=device, dtype=torch.float32)
    x = torch.arange(width, device=device, dtype=torch.float32)
    y_angle = y[:, None] * frequency[None, :]
    x_angle = x[:, None] * frequency[None, :]
    y_embed = torch.cat((torch.sin(y_angle), torch.cos(y_angle)), dim=-1)
    x_embed = torch.cat((torch.sin(x_angle), torch.cos(x_angle)), dim=-1)
    y_grid = y_embed[:, None, :].expand(height, width, axis_dim)
    x_grid = x_embed[None, :, :].expand(height, width, axis_dim)
    return torch.cat((y_grid, x_grid), dim=-1).reshape(1, height * width, embedding_dim).to(dtype=dtype)


class TokenQuerySourceBlock(nn.Module):
    """One semantic-before-visual pre-norm source-query block."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        head_dim: int,
        ffn_dim: int,
        enable_query_self_attention: bool,
    ):
        super().__init__()
        self.enable_query_self_attention = bool(enable_query_self_attention)
        if self.enable_query_self_attention:
            self.self_norm = nn.LayerNorm(d_model)
            self.self_attention = CrossAttention(d_model, head_dim, num_heads)
        else:
            self.self_norm = None
            self.self_attention = None
        self.semantic_norm = nn.LayerNorm(d_model)
        self.semantic_attention = CrossAttention(d_model, head_dim, num_heads)
        self.visual_norm = nn.LayerNorm(d_model)
        self.visual_attention = CrossAttention(d_model, head_dim, num_heads)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(
        self,
        query: torch.Tensor,
        *,
        semantic_memory: torch.Tensor,
        semantic_mask: torch.Tensor,
        visual_memory: torch.Tensor,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.self_attention is not None:
            normalized = self.self_norm(query)
            query = query + self.self_attention(normalized, normalized)
        semantic_residual = self.semantic_attention(
            self.semantic_norm(query), semantic_memory, ctx_mask=semantic_mask
        )
        query = query + semantic_residual
        visual_residual = self.visual_attention(self.visual_norm(query), visual_memory)
        query = query + visual_residual
        query = query + self.ffn(self.ffn_norm(query))
        diagnostics = {}
        if collect_diagnostics:
            diagnostics = {
                "query_norm": query.detach().float().norm(dim=-1).mean(),
                "semantic_residual_norm": semantic_residual.detach().float().norm(dim=-1).mean(),
                "visual_residual_norm": visual_residual.detach().float().norm(dim=-1).mean(),
            }
        return query, diagnostics


class TokenQueryObservationActionSource(nn.Module):
    """Build fixed-representation flow sources from structured observation tokens."""

    builder_type = "token_query_v1"
    source_builder_version = 1
    visual_tokenization = "conv3x3_s1_x2_flatten_hw_2d_sinusoidal"
    fusion_order = (
        "query_self_attention_if_enabled",
        "language_proprio_cross_attention",
        "visual_cross_attention",
        "ffn",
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
        dropout: float = 0.0,
        enable_query_self_attention: bool = True,
        source_init_seed: int = 0,
    ):
        super().__init__()
        values = {
            "latent_dim": latent_dim,
            "text_dim": text_dim,
            "action_dim": action_dim,
            "d_model": d_model,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "num_layers": num_layers,
            "ffn_dim": ffn_dim,
        }
        if any(int(value) <= 0 for value in values.values()):
            raise ValueError(f"Token-query dimensions must be positive, got {values}.")
        if int(num_heads) * int(head_dim) != int(d_model):
            raise ValueError("num_heads * head_dim must equal d_model.")
        if int(d_model) % 4:
            raise ValueError("d_model must be divisible by four for 2-D sinusoidal positions.")
        if float(dropout) != 0.0:
            raise ValueError("token_query_v1 requires dropout=0.0.")
        if proprio_dim is not None and int(proprio_dim) <= 0:
            raise ValueError("proprio_dim must be positive when provided.")

        self.latent_dim = int(latent_dim)
        self.text_dim = int(text_dim)
        self.action_dim = int(action_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.num_layers = int(num_layers)
        self.ffn_dim = int(ffn_dim)
        self.dropout = float(dropout)
        self.enable_query_self_attention = bool(enable_query_self_attention)
        self.source_init_seed = int(source_init_seed)
        self._last_diagnostics: dict[str, torch.Tensor] = {}

        # Source initialization must not perturb the shared model's global RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.source_init_seed)
            self.visual_stem = nn.Sequential(
                nn.Conv2d(self.latent_dim, self.d_model, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(self.d_model, self.d_model, kernel_size=3, padding=1),
                nn.SiLU(),
            )
            self.text_projection = nn.Sequential(
                nn.LayerNorm(self.text_dim),
                nn.Linear(self.text_dim, self.d_model),
                nn.SiLU(),
            )
            self.proprio_projection = (
                nn.Sequential(
                    nn.LayerNorm(self.proprio_dim),
                    nn.Linear(self.proprio_dim, self.d_model),
                    nn.SiLU(),
                )
                if self.proprio_dim is not None
                else None
            )
            self.visual_type_embedding = nn.Parameter(torch.empty(1, 1, self.d_model))
            self.language_type_embedding = nn.Parameter(torch.empty(1, 1, self.d_model))
            self.proprio_type_embedding = (
                nn.Parameter(torch.empty(1, 1, self.d_model))
                if self.proprio_dim is not None
                else None
            )
            self.query_seed = nn.Parameter(torch.empty(1, 1, self.d_model))
            self.blocks = nn.ModuleList(
                TokenQuerySourceBlock(
                    d_model=self.d_model,
                    num_heads=self.num_heads,
                    head_dim=self.head_dim,
                    ffn_dim=self.ffn_dim,
                    enable_query_self_attention=self.enable_query_self_attention,
                )
                for _ in range(self.num_layers)
            )
            self.output_norm = nn.LayerNorm(self.d_model)
            self.output_projection = nn.Linear(self.d_model, self.action_dim)
            nn.init.normal_(self.visual_type_embedding, mean=0.0, std=0.02)
            nn.init.normal_(self.language_type_embedding, mean=0.0, std=0.02)
            if self.proprio_type_embedding is not None:
                nn.init.normal_(self.proprio_type_embedding, mean=0.0, std=0.02)
            nn.init.normal_(self.query_seed, mean=0.0, std=0.02)

    def last_diagnostics(self) -> dict[str, torch.Tensor]:
        return dict(self._last_diagnostics)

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

        query = self.query_seed.to(device=visual_tokens.device, dtype=visual_tokens.dtype).expand(
            batch_size, int(action_horizon), -1
        )
        if int(action_horizon) > 1:
            query = query + _sinusoidal_1d(
                int(action_horizon), self.d_model, device=query.device, dtype=query.dtype
            ).unsqueeze(0)
        block_diagnostics: dict[str, torch.Tensor] = {}
        if collect_diagnostics:
            block_diagnostics.update({
                "visual_token_norm": visual_tokens.detach().float().norm(dim=-1).mean(),
                "language_token_norm": language_tokens.detach().float().norm(dim=-1).mean(),
            })
        if collect_diagnostics and self.proprio_projection is not None:
            block_diagnostics["proprio_token_norm"] = proprio_token.detach().float().norm(dim=-1).mean()
        for index, block in enumerate(self.blocks):
            query, diagnostics = block(
                query,
                semantic_memory=semantic_memory,
                semantic_mask=semantic_mask,
                visual_memory=visual_tokens,
                collect_diagnostics=collect_diagnostics,
            )
            for name, value in diagnostics.items():
                block_diagnostics[f"block_{index}_{name}"] = value
        self._last_diagnostics = block_diagnostics if collect_diagnostics else {}
        return self.output_projection(self.output_norm(query))
