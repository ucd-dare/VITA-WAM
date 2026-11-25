"""Explicit registry for observation-derived FastWAM action sources."""

from __future__ import annotations

from typing import Any, Optional

from .action_source import ObservationActionSource
from .action_source_token_query import TokenQueryObservationActionSource
from .action_source_token_query_multi import MultiQueryLatentActionSource
from .action_source_token_query_video_kv import VideoKVQueryLatentActionSource
from .action_source_workspace import WorkspaceRawActionSource


LEGACY_POOLED_V1 = "legacy_pooled_v1"
TOKEN_QUERY_V1 = "token_query_v1"
TOKEN_QUERY_MULTI_V1 = "token_query_multi_v1"
TOKEN_QUERY_MULTI_VIDEO_KV_V1 = "token_query_multi_video_kv_v1"
TOKEN_QUERY_WORKSPACE_V1 = "token_query_workspace_v1"
SUPPORTED_OBSERVATION_SOURCE_BUILDERS = (
    LEGACY_POOLED_V1,
    TOKEN_QUERY_V1,
    TOKEN_QUERY_MULTI_V1,
    TOKEN_QUERY_MULTI_VIDEO_KV_V1,
    TOKEN_QUERY_WORKSPACE_V1,
)


def resolve_observation_source_builder_type(config: dict[str, Any]) -> str:
    value = config.get("builder_type")
    if value is None:
        return LEGACY_POOLED_V1
    builder_type = str(value).strip().lower()
    if builder_type not in SUPPORTED_OBSERVATION_SOURCE_BUILDERS:
        raise ValueError(
            f"Unsupported action_source.builder_type={builder_type!r}; expected one of "
            f"{SUPPORTED_OBSERVATION_SOURCE_BUILDERS}."
        )
    return builder_type


def build_observation_action_source(
    config: dict[str, Any],
    *,
    latent_dim: int,
    text_dim: int,
    action_dim: int,
    proprio_dim: Optional[int],
    uses_latent_actions: bool,
    video_kv_dim: Optional[int] = None,
):
    builder_type = resolve_observation_source_builder_type(config)
    if builder_type == LEGACY_POOLED_V1:
        builder = ObservationActionSource(
            latent_dim=latent_dim,
            text_dim=text_dim,
            action_dim=action_dim,
            proprio_dim=proprio_dim,
            hidden_dim=int(config.get("builder_hidden_dim", 256)),
            position_dim=int(config.get("builder_position_dim", 32)),
        )
    elif builder_type == TOKEN_QUERY_V1:
        builder = TokenQueryObservationActionSource(
            latent_dim=latent_dim,
            text_dim=text_dim,
            action_dim=action_dim,
            proprio_dim=proprio_dim,
            d_model=int(config.get("d_model", 512)),
            num_heads=int(config.get("num_heads", 8)),
            head_dim=int(config.get("head_dim", 64)),
            num_layers=int(config.get("num_layers", 4)),
            ffn_dim=int(config.get("ffn_dim", 2048)),
            dropout=float(config.get("dropout", 0.0)),
            enable_query_self_attention=not uses_latent_actions,
            source_init_seed=int(config.get("source_init_seed", 0)),
        )
    elif builder_type in {TOKEN_QUERY_MULTI_V1, TOKEN_QUERY_MULTI_VIDEO_KV_V1}:
        if not uses_latent_actions:
            raise ValueError(f"{builder_type} is D-only and requires observation_latent mode.")
        builder_class = MultiQueryLatentActionSource
        extra_kwargs = {}
        if builder_type == TOKEN_QUERY_MULTI_VIDEO_KV_V1:
            if video_kv_dim is None:
                raise ValueError("video_kv_dim is required for the video-KV Q-former source")
            builder_class = VideoKVQueryLatentActionSource
            extra_kwargs["video_kv_dim"] = int(video_kv_dim)
        builder = builder_class(
            latent_dim=latent_dim,
            text_dim=text_dim,
            action_dim=action_dim,
            proprio_dim=proprio_dim,
            d_model=int(config.get("d_model", 512)),
            num_heads=int(config.get("num_heads", 8)),
            head_dim=int(config.get("head_dim", 64)),
            num_layers=int(config.get("num_layers", 4)),
            ffn_dim=int(config.get("ffn_dim", 2048)),
            num_internal_queries=int(config.get("num_internal_queries", 16)),
            use_query_self_attention=bool(config.get("use_query_self_attention", True)),
            internal_query_position_type=str(config.get("internal_query_position_type", "none")),
            readout_type=str(config.get("readout_type", "learned_query_attention")),
            num_output_queries=int(config.get("num_output_queries", 1)),
            dropout=float(config.get("dropout", 0.0)),
            source_init_seed=int(config.get("source_init_seed", 0)),
            **extra_kwargs,
        )
    elif builder_type == TOKEN_QUERY_WORKSPACE_V1:
        if uses_latent_actions or config.get("mode", "observation") != "observation":
            raise ValueError("token_query_workspace_v1 requires raw observation mode, not latent actions.")
        dimension_defaults = {
            "d_model": 512, "num_heads": 8, "head_dim": 64, "num_layers": 4,
            "ffn_dim": 2048, "num_internal_queries": 16, "output_tokens": 32,
        }
        allowed = set(dimension_defaults) | {
            "mode", "builder_type", "dropout", "source_init_seed", "temporal_head_type",
            "residual_noise_scale", "keep_video_conditioning", "stop_gradient",
        }
        unknown = sorted(set(config) - allowed)
        if unknown:
            raise ValueError(f"Unknown token_query_workspace_v1 configuration keys: {unknown}.")
        builder = WorkspaceRawActionSource(
            latent_dim=latent_dim, text_dim=text_dim, action_dim=action_dim,
            proprio_dim=proprio_dim,
            **{key: config.get(key, default) for key, default in dimension_defaults.items()},
            temporal_head_type=config.get("temporal_head_type", "none"),
            dropout=float(config.get("dropout", 0.0)),
            source_init_seed=int(config.get("source_init_seed", 0)),
        )
    else:  # pragma: no cover - registry resolution already rejects this.
        raise AssertionError(builder_type)
    return builder_type, builder


def source_builder_checkpoint_metadata(
    builder_type: str,
    builder,
    *,
    mode: str,
    output_tokens: int,
    output_dim: int,
) -> dict[str, Any]:
    if builder_type == LEGACY_POOLED_V1:
        return {
            "mode": mode,
            "builder_type": builder_type,
            "source_builder_version": 1,
            "source_d_model": int(builder.hidden_dim),
            "source_num_layers": None,
            "source_num_heads": None,
            "source_output_tokens": int(output_tokens),
            "source_output_dim": int(output_dim),
            "source_visual_tokenization": "conv3x3_s1_x2_global_average_pool",
            "source_fusion_order": "global_pool_then_concat_mlp",
        }
    if builder_type == TOKEN_QUERY_V1:
        return {
            "mode": mode,
            "builder_type": builder_type,
            "source_builder_version": int(builder.source_builder_version),
            "source_d_model": int(builder.d_model),
            "source_num_layers": int(builder.num_layers),
            "source_num_heads": int(builder.num_heads),
            "source_output_tokens": int(output_tokens),
            "source_output_dim": int(output_dim),
            "source_visual_tokenization": str(builder.visual_tokenization),
            "source_fusion_order": list(builder.fusion_order),
        }
    if builder_type in {TOKEN_QUERY_MULTI_V1, TOKEN_QUERY_MULTI_VIDEO_KV_V1}:
        if builder_type == TOKEN_QUERY_MULTI_VIDEO_KV_V1 and (
            mode != "observation_latent" or output_tokens != 1 or output_dim != builder.action_dim
        ):
            raise ValueError("Video-KV source metadata does not match the D latent-action contract")
        metadata = {
            "mode": mode,
            "builder_type": builder_type,
            "source_builder_version": int(builder.source_builder_version),
            "source_d_model": int(builder.d_model),
            "source_num_layers": int(builder.num_layers),
            "source_num_heads": int(builder.num_heads),
            "source_ffn_dim": int(builder.ffn_dim),
            "source_output_tokens": int(output_tokens),
            "source_output_dim": int(output_dim),
            "source_visual_tokenization": str(builder.visual_tokenization),
            "source_fusion_order": list(builder.fusion_order),
            "source_num_internal_queries": int(builder.num_internal_queries),
            "source_query_self_attention": bool(builder.use_query_self_attention),
            "source_internal_query_position_type": str(builder.internal_query_position_type),
            "source_readout_type": str(builder.readout_type),
            "source_num_output_queries": int(builder.num_output_queries),
            "source_dropout": float(builder.dropout),
        }
        if builder_type == TOKEN_QUERY_MULTI_VIDEO_KV_V1:
            metadata.update({
                "source_video_kv_dim": int(builder.video_kv_dim),
                "source_video_kv_layer": builder.video_kv_layer,
                "source_video_kv_frame": builder.video_kv_frame,
                "source_video_kv_adapter": builder.video_kv_adapter,
                "source_video_kv_key_semantics": "post_rmsnorm_post_rope",
                "source_video_kv_value_semantics": "post_v_projection",
            })
        return metadata
    if builder_type == TOKEN_QUERY_WORKSPACE_V1:
        if mode != "observation" or output_tokens != builder.output_tokens or output_dim != builder.action_dim:
            raise ValueError("Workspace source metadata does not match the raw-action output contract.")
        return {
            "mode": mode,
            "builder_type": builder_type,
            "source_builder_version": int(builder.source_builder_version),
            "source_d_model": int(builder.d_model),
            "source_num_layers": int(builder.num_layers),
            "source_num_heads": int(builder.num_heads),
            "source_head_dim": int(builder.head_dim),
            "source_ffn_dim": int(builder.ffn_dim),
            "source_output_tokens": int(output_tokens),
            "source_output_dim": int(output_dim),
            "source_visual_tokenization": str(builder.visual_tokenization),
            "source_fusion_order": list(builder.fusion_order),
            "source_num_internal_queries": int(builder.num_internal_queries),
            "source_internal_query_position_type": "none",
            "source_readout_type": "learned_temporal_queries_attention_ffn_v1",
            "source_readout_self_attention": False,
            "source_query_initialization": "independent_normal_std_0.02_v1",
            "source_temporal_head_type": builder.temporal_head_type,
            "source_temporal_head_config": (
                {"kernel_size": 3, "num_convs": 2, "norm": "per_token_layer_norm",
                 "activation": "silu", "last_conv_init": "zero"}
                if builder.supports_action_padding else None
            ),
            "source_action_padding_semantics": (
                "mask_before_each_conv_and_residual_keep_readout_v1"
                if builder.supports_action_padding else "independent_readout_v1"
            ),
            "source_text_mask_semantics": "honor_input_mask_legacy_zero_visible_pipeline",
            "source_camera_identity": "stitched_spatial_positions",
            "source_dropout": float(builder.dropout),
        }
    raise ValueError(f"Unknown builder type for checkpoint metadata: {builder_type!r}")
