"""D Q-former source that reads the final video DiT layer's current-frame K/V."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .action_source_token_query_multi import MultiQueryLatentActionSource
from .wan_video_dit import flash_attention


class VideoKVQueryLatentActionSource(MultiQueryLatentActionSource):
    """Keep the D query architecture while replacing only its visual memory.

    ``video_kv`` contains distinct final-layer keys and values ``[B,S,D_video]``
    from clean current-frame tokens at video timestep zero. Shared adapters map
    each stream to the existing Q-former width. Every fusion block then uses its
    original visual attention projections on the corresponding adapted stream.
    Current VAE latents are accepted for interface/shape validation only.
    """

    builder_type = "token_query_multi_video_kv_v1"
    requires_video_kv = True
    source_builder_version = 1
    visual_tokenization = "video_dit_last_layer_current_frame_kv"
    video_kv_layer = "last"
    video_kv_frame = "current_frame_t0"
    video_kv_adapter = "separate_shared_linear_k_v"

    def __init__(self, *, video_kv_dim: int, **kwargs):
        if int(video_kv_dim) <= 0:
            raise ValueError("video_kv_dim must be positive")
        # Construct all shared parameters in exactly the original order/seed.
        super().__init__(**kwargs)
        del self._base.visual_stem
        del self._base.visual_type_embedding
        self.video_kv_dim = int(video_kv_dim)
        with torch.random.fork_rng(devices=[]):
            # These modules initialize on CPU. Seeding only its generator also
            # preserves the CUDA RNG state left by the original source setup.
            torch.random.default_generator.manual_seed(self.source_init_seed + 2_000_003)
            self.video_key_adapter = nn.Linear(self.video_kv_dim, self.d_model)
            self.video_value_adapter = nn.Linear(self.video_kv_dim, self.d_model)

    def _semantic_memory(self, text_context, text_context_mask, current_proprio):
        batch_size = int(text_context.shape[0])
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
            semantic_valid.append(torch.ones(batch_size, 1, device=text_context.device, dtype=torch.bool))
        elif current_proprio is not None:
            raise ValueError("current_proprio was provided but proprio_dim is not configured.")
        return language_tokens, torch.cat(semantic_tokens, dim=1), torch.cat(semantic_valid, dim=1)[:, None, None, :]

    def forward(
        self,
        *,
        first_frame_latents: torch.Tensor,
        video_kv: dict[str, torch.Tensor],
        text_context: torch.Tensor,
        text_context_mask: torch.Tensor,
        action_horizon: int,
        current_proprio: Optional[torch.Tensor] = None,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        if int(action_horizon) != 1:
            raise ValueError("token_query_multi_video_kv_v1 is D-only and requires action_horizon=1.")
        if first_frame_latents.ndim != 5 or first_frame_latents.shape[2] != 1:
            raise ValueError("first_frame_latents must contain the current frame as [B,C,1,H,W]")
        if first_frame_latents.shape[1] != self.latent_dim:
            raise ValueError(f"Expected {self.latent_dim} latent channels, got {first_frame_latents.shape[1]}.")
        if text_context.ndim != 3 or text_context_mask.ndim != 2:
            raise ValueError("text_context/text_context_mask must be [B,L,D]/[B,L].")
        if text_context.shape[:2] != text_context_mask.shape or text_context.shape[-1] != self.text_dim:
            raise ValueError("Text context dimensions or mask do not match the configured source.")
        batch_size = int(first_frame_latents.shape[0])
        if text_context.shape[0] != batch_size:
            raise ValueError("Text and latent batch sizes must match.")
        if not isinstance(video_kv, dict) or not {"k", "v"} <= video_kv.keys():
            raise ValueError("video_kv must contain separate 'k' and 'v' tensors")
        key, value = video_kv["k"], video_kv["v"]
        if not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor):
            raise ValueError("video_kv keys and values must be tensors")
        if key.ndim != 3 or value.shape != key.shape:
            raise ValueError("video_kv keys and values must have matching [B,S,D_video] shapes")
        if key.shape[0] != batch_size or key.shape[1] <= 0 or key.shape[2] != self.video_kv_dim:
            raise ValueError(f"video_kv must be [B,S,{self.video_kv_dim}] with matching batch and nonempty tokens")
        if key.device != value.device or key.dtype != value.dtype or not key.is_floating_point():
            raise ValueError("video_kv keys and values must share floating dtype and device")
        if key.device != text_context.device:
            raise ValueError("video_kv and text context must share a device")

        visual_keys = self.video_key_adapter(key)
        visual_values = self.video_value_adapter(value)
        language_tokens, semantic_memory, semantic_mask = self._semantic_memory(
            text_context, text_context_mask, current_proprio
        )
        query = self.query_slots.to(device=visual_keys.device, dtype=visual_keys.dtype).expand(batch_size, -1, -1)
        shape_trace = {}
        diagnostics = {}
        if collect_diagnostics:
            shape_trace.update({
                "video_keys": tuple(key.shape), "video_values": tuple(value.shape),
                "adapted_visual_keys": tuple(visual_keys.shape),
                "adapted_visual_values": tuple(visual_values.shape),
                "language_tokens": tuple(language_tokens.shape),
                "semantic_memory": tuple(semantic_memory.shape), "initial_queries": tuple(query.shape),
            })
            diagnostics.update({
                "visual_key_token_norm": visual_keys.detach().float().norm(dim=-1).mean(),
                "visual_value_token_norm": visual_values.detach().float().norm(dim=-1).mean(),
                "language_token_norm": language_tokens.detach().float().norm(dim=-1).mean(),
                "initial_query_norm": query.detach().float().norm(dim=-1).mean(),
            })

        for index, (self_norm, self_attention, block) in enumerate(
            zip(self.query_self_norms, self.query_self_attentions, self.blocks)
        ):
            normalized = self_norm(query)
            self_residual = self_attention(normalized, normalized)
            query = query + self_residual
            semantic_residual = block.semantic_attention(
                block.semantic_norm(query), semantic_memory, ctx_mask=semantic_mask
            )
            query = query + semantic_residual
            attention = block.visual_attention
            q = attention.norm_q(attention.q(block.visual_norm(query)))
            k = attention.norm_k(attention.k(visual_keys))
            v = attention.v(visual_values)
            visual_residual = attention.o(flash_attention(q=q, k=k, v=v, num_heads=attention.num_heads))
            query = query + visual_residual
            query = query + block.ffn(block.ffn_norm(query))
            if collect_diagnostics:
                shape_trace[f"block_{index}_queries"] = tuple(query.shape)
                diagnostics.update({
                    f"block_{index}_self_residual_norm": self_residual.detach().float().norm(dim=-1).mean(),
                    f"block_{index}_semantic_residual_norm": semantic_residual.detach().float().norm(dim=-1).mean(),
                    f"block_{index}_visual_residual_norm": visual_residual.detach().float().norm(dim=-1).mean(),
                    f"block_{index}_query_norm": query.detach().float().norm(dim=-1).mean(),
                })
        source = self.readout_from_slots(query, collect_diagnostics=collect_diagnostics)
        if collect_diagnostics:
            shape_trace.update({"readout": (batch_size, 1, self.d_model), "source": tuple(source.shape)})
            normalized_queries = torch.nn.functional.normalize(query.detach().float(), dim=-1)
            cosine = torch.matmul(normalized_queries, normalized_queries.transpose(-2, -1))
            off_diagonal = ~torch.eye(self.num_internal_queries, device=query.device, dtype=torch.bool).unsqueeze(0)
            self._last_slot_diagnostics.update({
                "per_query_norm": query.detach().float().norm(dim=-1).mean(dim=0),
                "pairwise_query_cosine": cosine.mean(dim=0),
                "pairwise_query_cosine_offdiag_mean": cosine[off_diagonal.expand_as(cosine)].mean(),
                "query_effective_rank": self._effective_rank(query.detach()),
                "source_norm": source.detach().float().norm(dim=-1).mean(),
                "source_finite": torch.isfinite(source.detach()).all(),
            })
            diagnostics["final_query_norm"] = query.detach().float().norm(dim=-1).mean()
            diagnostics["readout_source_norm"] = source.detach().float().norm(dim=-1).mean()
            diagnostics["query_effective_rank"] = self._last_slot_diagnostics["query_effective_rank"]
            self._last_shape_trace = shape_trace
            self._last_diagnostics = diagnostics
        else:
            self._last_shape_trace = {}
            self._last_slot_diagnostics = {}
            self._last_diagnostics = {}
        return source
