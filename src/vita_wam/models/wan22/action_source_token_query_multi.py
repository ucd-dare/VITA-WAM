"""D-only multi-query observation source with a learned one-token readout.

The learned queries are unordered internal multimodal representation slots.
They do not correspond to action timesteps and receive no temporal position.
After four query-fusion blocks, a separate learned query attends to all slots
and compresses them into the existing single-token latent-flow source.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from .action_source_token_query import TokenQueryObservationActionSource, _sinusoidal_2d
from .wan_video_dit import CrossAttention


class MultiQueryLatentActionSource(nn.Module):
    """Build one latent flow-source token from multiple internal query slots.

    Inputs:
        first_frame_latents: current VAE latent ``[B, C, 1, H, W]``.
        text_context: tokenwise language context ``[B, L, text_dim]``.
        text_context_mask: boolean valid-token mask ``[B, L]``.
        action_horizon: must be one; the output is a single latent token.
        current_proprio: optional current state ``[B, proprio_dim]``.

    Internal contract:
        ``num_internal_queries`` independent learned slots ``[B, M, d_model]``
        are fused bidirectionally. They are representation slots, not temporal
        action queries. A learned readout query compresses them to one token.

    Output:
        Latent action-flow source ``[B, 1, action_dim]``.
    """

    builder_type = "token_query_multi_v1"
    source_builder_version = 1
    visual_tokenization = "conv3x3_s1_x2_flatten_hw_2d_sinusoidal"
    fusion_order = (
        "bidirectional_query_self_attention",
        "language_proprio_cross_attention",
        "visual_cross_attention",
        "ffn",
        "learned_query_attention_readout",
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
        use_query_self_attention: bool = True,
        internal_query_position_type: str = "none",
        readout_type: str = "learned_query_attention",
        num_output_queries: int = 1,
        dropout: float = 0.0,
        source_init_seed: int = 0,
    ):
        super().__init__()
        if int(num_internal_queries) <= 1:
            raise ValueError("token_query_multi_v1 requires num_internal_queries > 1.")
        if not bool(use_query_self_attention):
            raise ValueError("token_query_multi_v1 requires bidirectional query self-attention.")
        if str(internal_query_position_type).strip().lower() != "none":
            raise ValueError("token_query_multi_v1 does not permit internal query positional encoding.")
        if str(readout_type).strip().lower() != "learned_query_attention":
            raise ValueError("token_query_multi_v1 requires readout_type=learned_query_attention.")
        if int(num_output_queries) != 1:
            raise ValueError("token_query_multi_v1 requires exactly one output query.")

        # Construct the historical D-v1 source first. This preserves the exact
        # initialization and implementation of every common projection, context
        # attention, FFN, and output parameter. New-only modules are added below
        # under a separate RNG substream and cannot perturb global initialization.
        self._base = TokenQueryObservationActionSource(
            latent_dim=latent_dim,
            text_dim=text_dim,
            action_dim=action_dim,
            proprio_dim=proprio_dim,
            d_model=d_model,
            num_heads=num_heads,
            head_dim=head_dim,
            num_layers=num_layers,
            ffn_dim=ffn_dim,
            dropout=dropout,
            enable_query_self_attention=False,
            source_init_seed=source_init_seed,
        )
        # Constructing the legacy seed preserves the RNG sequence above. It is
        # not part of this architecture and must not remain as a dead parameter.
        del self._base.query_seed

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
        self.source_init_seed = int(source_init_seed)
        self.num_internal_queries = int(num_internal_queries)
        self.use_query_self_attention = True
        self.internal_query_position_type = "none"
        self.readout_type = "learned_query_attention"
        self.num_output_queries = 1

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.source_init_seed + 1_000_003)
            self.query_slots = nn.Parameter(torch.empty(1, self.num_internal_queries, self.d_model))
            self.query_self_norms = nn.ModuleList(
                nn.LayerNorm(self.d_model) for _ in range(self.num_layers)
            )
            self.query_self_attentions = nn.ModuleList(
                CrossAttention(self.d_model, self.head_dim, self.num_heads)
                for _ in range(self.num_layers)
            )
            self.readout_query = nn.Parameter(torch.empty(1, 1, self.d_model))
            self.readout_query_norm = nn.LayerNorm(self.d_model)
            self.readout_memory_norm = nn.LayerNorm(self.d_model)
            self.readout_attention = CrossAttention(self.d_model, self.head_dim, self.num_heads)
            nn.init.normal_(self.query_slots, mean=0.0, std=0.02)
            nn.init.normal_(self.readout_query, mean=0.0, std=0.02)

        self._last_diagnostics: dict[str, torch.Tensor] = {}
        self._last_shape_trace: dict[str, tuple[int, ...]] = {}
        self._last_slot_diagnostics: dict[str, torch.Tensor] = {}

    @property
    def visual_stem(self) -> nn.Module:
        return self._base.visual_stem

    @property
    def text_projection(self) -> nn.Module:
        return self._base.text_projection

    @property
    def proprio_projection(self) -> Optional[nn.Module]:
        return self._base.proprio_projection

    @property
    def blocks(self) -> nn.ModuleList:
        return self._base.blocks

    @property
    def output_norm(self) -> nn.Module:
        return self._base.output_norm

    @property
    def output_projection(self) -> nn.Module:
        return self._base.output_projection

    def last_diagnostics(self) -> dict[str, torch.Tensor]:
        """Return scalar detached diagnostics safe for the existing trainer logger."""
        return dict(self._last_diagnostics)

    def last_shape_trace(self) -> dict[str, tuple[int, ...]]:
        """Return the most recent internal tensor shapes."""
        return dict(self._last_shape_trace)

    def last_slot_diagnostics(self) -> dict[str, torch.Tensor]:
        """Return detached per-slot/readout initialization diagnostics."""
        return {name: value.clone() for name, value in self._last_slot_diagnostics.items()}

    @staticmethod
    def _effective_rank(slots: torch.Tensor) -> torch.Tensor:
        centered = slots.float() - slots.float().mean(dim=1, keepdim=True)
        singular_values = torch.linalg.svdvals(centered)
        energy = singular_values.square()
        probabilities = energy / energy.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        entropy = -(probabilities * probabilities.clamp_min(1.0e-12).log()).sum(dim=-1)
        return entropy.exp().mean()

    @staticmethod
    def _attention_probabilities(
        attention: CrossAttention,
        query: torch.Tensor,
        memory: torch.Tensor,
    ) -> torch.Tensor:
        q = attention.norm_q(attention.q(query))
        k = attention.norm_k(attention.k(memory))
        batch, query_length, _ = q.shape
        memory_length = int(k.shape[1])
        q = q.view(batch, query_length, attention.num_heads, attention.attn_head_dim).transpose(1, 2)
        k = k.view(batch, memory_length, attention.num_heads, attention.attn_head_dim).transpose(1, 2)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(attention.attn_head_dim)
        return torch.softmax(scores, dim=-1)

    def readout_from_slots(
        self,
        slots: torch.Tensor,
        *,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        """Compress internal slots ``[B,M,512]`` to one latent source token."""
        if slots.ndim != 3 or slots.shape[1:] != (self.num_internal_queries, self.d_model):
            raise ValueError(
                "slots must be [B,num_internal_queries,d_model], got "
                f"{tuple(slots.shape)}."
            )
        readout = self.readout_query.to(device=slots.device, dtype=slots.dtype).expand(slots.shape[0], -1, -1)
        normalized_readout = self.readout_query_norm(readout)
        normalized_slots = self.readout_memory_norm(slots)
        readout_weights = None
        if collect_diagnostics:
            readout_weights = self._attention_probabilities(
                self.readout_attention, normalized_readout, normalized_slots
            )
        readout = readout + self.readout_attention(normalized_readout, normalized_slots)
        source = self.output_projection(self.output_norm(readout))
        expected = (int(slots.shape[0]), 1, self.action_dim)
        if tuple(source.shape) != expected:
            raise RuntimeError(f"token_query_multi_v1 source shape mismatch: {tuple(source.shape)} vs {expected}.")
        if readout_weights is not None:
            self._last_slot_diagnostics["readout_attention_weights"] = (
                readout_weights.detach().mean(dim=(0, 1, 2))
            )
        return source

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
        if int(action_horizon) != 1:
            raise ValueError("token_query_multi_v1 is D-only and requires action_horizon=1.")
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

        visual_grid = self.visual_stem(first_frame_latents[:, :, 0])
        _, _, height, width = visual_grid.shape
        visual_tokens = visual_grid.flatten(2).transpose(1, 2)
        visual_tokens = (
            visual_tokens
            + _sinusoidal_2d(
                height,
                width,
                self.d_model,
                device=visual_tokens.device,
                dtype=visual_tokens.dtype,
            )
            + self._base.visual_type_embedding.to(device=visual_tokens.device, dtype=visual_tokens.dtype)
        )

        language_tokens = self.text_projection(text_context)
        language_tokens = language_tokens + self._base.language_type_embedding.to(
            device=language_tokens.device, dtype=language_tokens.dtype
        )
        semantic_tokens = [language_tokens]
        semantic_valid = [text_context_mask.to(device=text_context.device, dtype=torch.bool)]
        if self.proprio_projection is not None:
            if current_proprio is None:
                raise ValueError("current_proprio is required for the configured proprio token.")
            if current_proprio.ndim != 2 or current_proprio.shape != (batch_size, self.proprio_dim):
                raise ValueError(
                    f"current_proprio must be {(batch_size, self.proprio_dim)}, "
                    f"got {tuple(current_proprio.shape)}."
                )
            proprio_token = self.proprio_projection(current_proprio).unsqueeze(1)
            proprio_token = proprio_token + self._base.proprio_type_embedding.to(
                device=proprio_token.device, dtype=proprio_token.dtype
            )
            semantic_tokens.append(proprio_token)
            semantic_valid.append(
                torch.ones(batch_size, 1, device=text_context.device, dtype=torch.bool)
            )
        elif current_proprio is not None:
            raise ValueError("current_proprio was provided but proprio_dim is not configured.")
        semantic_memory = torch.cat(semantic_tokens, dim=1)
        semantic_mask = torch.cat(semantic_valid, dim=1)[:, None, None, :]

        query = self.query_slots.to(device=visual_tokens.device, dtype=visual_tokens.dtype).expand(
            batch_size, -1, -1
        )
        shape_trace: dict[str, tuple[int, ...]] = {}
        block_diagnostics: dict[str, torch.Tensor] = {}
        if collect_diagnostics:
            shape_trace.update({
                "visual_tokens": tuple(visual_tokens.shape),
                "language_tokens": tuple(language_tokens.shape),
                "semantic_memory": tuple(semantic_memory.shape),
                "initial_queries": tuple(query.shape),
            })
            block_diagnostics.update({
                "visual_token_norm": visual_tokens.detach().float().norm(dim=-1).mean(),
                "language_token_norm": language_tokens.detach().float().norm(dim=-1).mean(),
                "initial_query_norm": query.detach().float().norm(dim=-1).mean(),
            })
        if collect_diagnostics and self.proprio_projection is not None:
            block_diagnostics["proprio_token_norm"] = proprio_token.detach().float().norm(dim=-1).mean()

        for index, (self_norm, self_attention, block) in enumerate(
            zip(self.query_self_norms, self.query_self_attentions, self.blocks)
        ):
            normalized = self_norm(query)
            self_residual = self_attention(normalized, normalized)
            query = query + self_residual
            query, diagnostics = block(
                query,
                semantic_memory=semantic_memory,
                semantic_mask=semantic_mask,
                visual_memory=visual_tokens,
                collect_diagnostics=collect_diagnostics,
            )
            if collect_diagnostics:
                shape_trace[f"block_{index}_queries"] = tuple(query.shape)
                block_diagnostics[f"block_{index}_self_residual_norm"] = (
                    self_residual.detach().float().norm(dim=-1).mean()
                )
                for name, value in diagnostics.items():
                    block_diagnostics[f"block_{index}_{name}"] = value

        source = self.readout_from_slots(
            query,
            collect_diagnostics=collect_diagnostics,
        )

        if collect_diagnostics:
            shape_trace["readout"] = (batch_size, 1, self.d_model)
            shape_trace["source"] = tuple(source.shape)
            normalized_queries = torch.nn.functional.normalize(query.detach().float(), dim=-1)
            pairwise_cosine = torch.matmul(
                normalized_queries, normalized_queries.transpose(-2, -1)
            )
            off_diagonal = ~torch.eye(
                self.num_internal_queries, device=query.device, dtype=torch.bool
            ).unsqueeze(0)
            self._last_slot_diagnostics.update(
                {
                    "per_query_norm": query.detach().float().norm(dim=-1).mean(dim=0),
                    "pairwise_query_cosine": pairwise_cosine.mean(dim=0),
                    "pairwise_query_cosine_offdiag_mean": pairwise_cosine[
                        off_diagonal.expand_as(pairwise_cosine)
                    ].mean(),
                    "query_effective_rank": self._effective_rank(query.detach()),
                    "source_norm": source.detach().float().norm(dim=-1).mean(),
                    "source_finite": torch.isfinite(source.detach()).all(),
                }
            )
            block_diagnostics["final_query_norm"] = (
                query.detach().float().norm(dim=-1).mean()
            )
            block_diagnostics["readout_source_norm"] = (
                source.detach().float().norm(dim=-1).mean()
            )
            block_diagnostics["query_effective_rank"] = self._last_slot_diagnostics[
                "query_effective_rank"
            ]
            self._last_shape_trace = shape_trace
            self._last_diagnostics = block_diagnostics
        else:
            self._last_shape_trace = {}
            self._last_slot_diagnostics = {}
            self._last_diagnostics = {}
        return source
