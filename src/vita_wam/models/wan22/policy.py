import time
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from vita_wam.utils.logging_config import get_logger

from .action_autoencoder import (
    LEGACY_MLP_DECODER_V1,
    VitaActionAutoencoder,
)
from .action_source_factory import (
    LEGACY_POOLED_V1,
    TOKEN_QUERY_MULTI_VIDEO_KV_V1,
    build_observation_action_source,
    source_builder_checkpoint_metadata,
)
from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)


class VitaWAM(torch.nn.Module):
    """MoT world model with video/action experts."""

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        action_source: Optional[dict[str, Any]] = None,
        action_autoencoder: Optional[dict[str, Any]] = None,
        action_conditioning: Optional[dict[str, Any]] = None,
        compile_training_denoise: bool = False,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        self.dit = self.mot

        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        # Optional aliases for consistency with Wan22Core naming.
        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self._configure_action_source(action_source, action_autoencoder)
        self._configure_action_conditioning(action_conditioning)
        self.compile_training_denoise = bool(compile_training_denoise)
        self.mot.compile_training_layers = self.compile_training_denoise

        self.to(self.device)

    def _inference_flat_parameter_items(self):
        items = [(f"dit.{name}", parameter) for name, parameter in self.dit.named_parameters()]
        for component_name in ("proprio_encoder", "action_source_builder", "action_autoencoder"):
            component = getattr(self, component_name, None)
            if component is not None:
                items.extend(
                    (f"{component_name}.{name}", parameter)
                    for name, parameter in component.named_parameters()
                )
        return [(name, parameter) for name, parameter in items if parameter.requires_grad]


    def _materialize_inference_parameter_layout(self, contract: dict[str, Any]) -> None:
        name = str(contract.get("name", "native_parameters_v1"))
        if name == "native_parameters_v1":
            return
        if name != "deepspeed_zero1_flat_trainable_v1":
            raise ValueError(f"Unsupported checkpoint inference parameter layout: {name!r}")
        items = self._inference_flat_parameter_items()
        actual_names = [item_name for item_name, _ in items]
        actual_shapes = [list(parameter.shape) for _, parameter in items]
        if actual_names != contract.get("parameter_names"):
            raise ValueError("Inference flat-layout parameter order differs from checkpoint contract.")
        if actual_shapes != contract.get("parameter_shapes"):
            raise ValueError("Inference flat-layout parameter shapes differ from checkpoint contract.")
        parameters = [parameter for _, parameter in items]
        flat = torch._utils._flatten_dense_tensors(
            [parameter.detach() for parameter in parameters]
        )
        if int(flat.numel()) != int(contract.get("parameter_numel", -1)):
            raise ValueError("Inference flat-layout parameter count differs from checkpoint contract.")
        offset = 0
        with torch.no_grad():
            for parameter in parameters:
                count = parameter.numel()
                parameter.data = flat.narrow(0, offset, count).view_as(parameter)
                offset += count
        # Keep the shared storage alive without registering a new state-dict tensor.
        self.__dict__["_inference_flat_parameter_buffer"] = flat

    def _configure_action_conditioning(
        self,
        action_conditioning: Optional[dict[str, Any]],
    ) -> None:
        """Configure direct repeated conditioning in the action expert.

        ``xattn_off`` bypasses only ActionDiT direct language/proprio
        cross-attention. Source construction, video context, and mixed
        video/action attention are intentionally unaffected.
        """
        cfg = dict(action_conditioning or {})
        mode = str(cfg.get("direct_lp_cross_attention", "full")).strip().lower()
        if mode not in {"full", "xattn_off"}:
            raise ValueError(
                "action_conditioning.direct_lp_cross_attention must be "
                f"full or xattn_off, got {mode!r}."
            )
        self.action_direct_lp_cross_attention_mode = mode
        self.action_cross_attention_forward_calls = 0
        if action_conditioning is None:
            self._action_cross_attention_counter_handles = []
            return
        self._action_cross_attention_counter_handles = [
            block.cross_attn.register_forward_pre_hook(self._count_action_cross_attention_call)
            for block in getattr(self.action_expert, "blocks", ())
            if hasattr(block, "cross_attn")
        ]

    def _count_action_cross_attention_call(self, _module, _args) -> None:
        self.action_cross_attention_forward_calls += 1


    def _action_context_payload(self, action_pre: dict[str, torch.Tensor]) -> Optional[dict]:
        if self.action_direct_lp_cross_attention_mode == "xattn_off":
            return None
        return {
            "context": action_pre["context"],
            "mask": action_pre["context_mask"],
        }

    def _configure_action_source(
        self,
        action_source: Optional[dict[str, Any]],
        action_autoencoder: Optional[dict[str, Any]],
    ):
        cfg = {
            "mode": "gaussian",
            "residual_noise_scale": 0.0,
            "keep_video_conditioning": True,
            "stop_gradient": False,
        }
        cfg.update(dict(action_source or {}))
        if "source_action_supervision" in cfg:
            raise ValueError(
                "action_source.source_action_supervision has been removed; "
                "use the standard flow-matching and optional rollout objectives."
            )
        mode = str(cfg.get("mode", "gaussian")).strip().lower()
        if mode not in {"gaussian", "observation", "observation_latent", "gaussian_latent"}:
            raise ValueError(
                f"Unsupported action_source.mode={mode!r}; expected gaussian, observation, "
                "observation_latent, or gaussian_latent."
            )
        self.action_source_mode = mode
        self.action_source_builder_type: Optional[str] = None
        self.action_source_output_tokens = 1 if mode in {"observation_latent", "gaussian_latent"} else int(
            cfg.get("output_tokens", 32)
        )
        if self.action_source_output_tokens <= 0:
            raise ValueError("action_source.output_tokens must be positive.")
        self.action_autoencoder = None
        self.gaussian_source_mean = 0.0
        self.gaussian_source_std = 1.0
        self.gaussian_source_seed_base = int(cfg.get("seed_base", 0))
        self.gaussian_source_statistics_checksum = cfg.get("statistics_checksum")
        if self.action_source_mode in {"observation_latent", "gaussian_latent"}:
            ae_cfg = dict(action_autoencoder or {})
            required = {"pred_horizon", "action_dim", "latent_dim"}
            missing = sorted(required - set(ae_cfg))
            if missing:
                raise ValueError(
                    "observation_latent mode requires action_autoencoder keys "
                    f"{sorted(required)}; missing={missing}."
                )
            latent_action_dim = int(ae_cfg["latent_dim"])
            if int(self.action_expert.action_dim) != latent_action_dim:
                raise ValueError(
                    "Latent ActionDiT width must equal action_autoencoder.latent_dim: "
                    f"{self.action_expert.action_dim} vs {latent_action_dim}."
                )
            self.action_autoencoder = VitaActionAutoencoder(
                pred_horizon=int(ae_cfg["pred_horizon"]),
                action_dim=int(ae_cfg["action_dim"]),
                latent_dim=latent_action_dim,
                encoder_hidden_dim=int(ae_cfg.get("encoder_hidden_dim", 512)),
                decoder_hidden_dim=int(ae_cfg.get("decoder_hidden_dim", 512)),
                encoder_num_layers=int(ae_cfg.get("encoder_num_layers", 4)),
                decoder_num_layers=int(ae_cfg.get("decoder_num_layers", 4)),
                decoder_type=str(ae_cfg.get("decoder_type", "mlp_v1")),
                temporal_decoder_seed_length=ae_cfg.get("temporal_decoder_seed_length"),
                temporal_decoder_channels=ae_cfg.get("temporal_decoder_channels"),
                temporal_decoder_norm_groups=ae_cfg.get(
                    "temporal_decoder_norm_groups"
                ),
            ).to(device=self.device, dtype=self.torch_dtype)
            if self.action_source_mode == "gaussian_latent":
                self.gaussian_source_mean = float(cfg.get("mean", 0.0))
                self.gaussian_source_std = float(cfg.get("std", 1.0))
                if self.gaussian_source_std <= 0.0:
                    raise ValueError("action_source.std must be positive in gaussian_latent mode.")
                if not self.gaussian_source_statistics_checksum:
                    raise ValueError(
                        "action_source.statistics_checksum is required in gaussian_latent mode."
                    )
        elif action_autoencoder:
            raise ValueError(
                "action_autoencoder is only valid when action_source.mode is "
                "observation_latent or gaussian_latent."
            )

        self.action_source_residual_noise_scale = float(cfg.get("residual_noise_scale", 0.0))
        if self.action_source_residual_noise_scale < 0.0:
            raise ValueError("action_source.residual_noise_scale must be non-negative.")
        self.action_source_keep_video_conditioning = bool(cfg.get("keep_video_conditioning", True))
        self.action_source_stop_gradient = bool(cfg.get("stop_gradient", False))
        if self.action_source_mode in {"gaussian", "gaussian_latent"}:
            if cfg.get("builder_type") is not None:
                raise ValueError("Gaussian action sources cannot configure action_source.builder_type.")
            self.action_source_builder = None
            return

        latent_dim = int(getattr(getattr(self.vae, "model", None), "z_dim", 0) or 0)
        if latent_dim <= 0:
            raise ValueError("Observation action source requires vae.model.z_dim to infer first-frame latent channels.")
        video_kv_dim = None
        if str(cfg.get("builder_type", "")).strip().lower() == TOKEN_QUERY_MULTI_VIDEO_KV_V1:
            video_kv_dim = int(self.video_expert.blocks[0].self_attn.attn_hidden_dim)
        self.action_source_builder_type, self.action_source_builder = build_observation_action_source(
            cfg,
            latent_dim=latent_dim,
            text_dim=self.text_dim,
            action_dim=int(self.action_expert.action_dim),
            proprio_dim=self.proprio_dim,
            uses_latent_actions=self.action_source_mode == "observation_latent",
            video_kv_dim=video_kv_dim,
        )
        self.action_source_builder = self.action_source_builder.to(device=self.device, dtype=self.torch_dtype)
        if self.uses_video_kv_action_source:
            self._validate_video_kv_source_contract()

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        action_source: Optional[dict[str, Any]] = None,
        action_autoencoder: Optional[dict[str, Any]] = None,
        action_conditioning: Optional[dict[str, Any]] = None,
        compile_training_denoise: bool = False,
    ):
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required for VitaWAM.from_wan22_pretrained().")
        if "text_dim" not in video_dit_config:
            raise ValueError("`video_dit_config['text_dim']` is required for FastWAM.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            action_source=action_source,
            action_autoencoder=action_autoencoder,
            action_conditioning=action_conditioning,
            compile_training_denoise=compile_training_denoise,
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN" if skip_dit_load_from_pretrain else action_dit_pretrained_path
            ),
        }
        return model

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        return self


    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        # FIXME: original implementation's zero padding is visible in cross-attn.
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype) # [B, 1, D]
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )


    @torch.no_grad()
    def _encode_input_image_latents_tensor(self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [B,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        if tiled:
            raise NotImplementedError("Batched VAE image encoding does not support tiled encoding.")
        # The current upstream VAE intentionally disables its legacy Python
        # per-video loop. Preserve the batch dimension and encode all input
        # images as one-frame videos through the supported tensor API.
        images = input_image.to(device=self.device).unsqueeze(2)
        return self.vae.model.encode(images, self.vae.scale)

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

        # video -> video
        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        # action -> action
        mask[video_seq_len:, video_seq_len:] = True
        # action -> first-frame video only
        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        mask[video_seq_len:, :first_frame_tokens] = True
        return mask

    @property
    def uses_video_kv_action_source(self) -> bool:
        return bool(getattr(self.action_source_builder, "requires_video_kv", False))

    def _validate_video_kv_source_contract(self) -> None:
        """Require the causal/timestep contract that makes training K/V clean."""
        if self.action_source_keep_video_conditioning:
            raise ValueError("Video-K/V Q-former sources require keep_video_conditioning=false.")
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError("Video-K/V Q-former sources require first_frame_causal video attention.")
        if not bool(getattr(self.video_expert, "seperated_timestep", False)):
            raise ValueError("Video-K/V Q-former sources require seperated_timestep=true.")
        if not bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False)):
            raise ValueError("Video-K/V Q-former sources require fused clean first-frame VAE latents.")
        if int(self.video_expert.patch_size[0]) != 1:
            raise ValueError("Video-K/V Q-former sources require temporal patch size 1.")

    def _video_forward_with_source_kv(
        self,
        *,
        latents_video: torch.Tensor,
        timestep_video: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
        return_prediction: bool = True,
    ) -> tuple[Optional[torch.Tensor], dict[str, torch.Tensor]]:
        """Capture the final layer's clean prefix during one video-only pass.

        With temporal patch size one, zero first-frame timesteps, and causal
        prefix attention, this prefix equals a standalone current-frame prefill
        at t=0. Training reuses its required video-loss pass and keeps gradients.
        """
        self._validate_video_kv_source_contract()
        if not fuse_vae_embedding_in_latents:
            raise ValueError("Video-K/V source capture requires fused clean first-frame latents.")
        video_pre = self.video_expert.pre_dit(
            x=latents_video, timestep=timestep_video,
            context=context, context_mask=context_mask, action=gt_action,
            fuse_vae_embedding_in_latents=True,
        )
        tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        video_mask = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            video_tokens_per_frame=tokens_per_frame,
            device=video_pre["tokens"].device,
        )
        video_tokens, video_kv = self.mot.forward_video_only_with_source_kv(
            video_tokens=video_pre["tokens"], video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={"context": video_pre["context"], "mask": video_pre["context_mask"]},
            video_attention_mask=video_mask, current_frame_tokens=tokens_per_frame,
        )
        prediction = self.video_expert.post_dit(video_tokens, video_pre) if return_prediction else None
        return prediction, video_kv

    def _build_observation_action_source(
        self,
        *,
        first_frame_latents: torch.Tensor,
        text_context: torch.Tensor,
        text_context_mask: torch.Tensor,
        action_horizon: int,
        current_proprio: Optional[torch.Tensor],
        rand_device: str = "cpu",
        generator: Optional[torch.Generator] = None,
        residual_noise: Optional[torch.Tensor] = None,
        collect_diagnostics: bool = False,
        action_is_pad: Optional[torch.Tensor] = None,
        video_kv: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if self.action_source_builder is None:
            raise ValueError("Observation action source requested but action_source_builder is not configured.")
        source_kwargs = {}
        if self.uses_video_kv_action_source:
            if video_kv is None:
                if first_frame_latents.ndim != 5 or first_frame_latents.shape[2] != 1:
                    raise ValueError("Source prefill requires only the current frame [B,C,1,H,W].")
                video_context = text_context.to(device=self.device, dtype=self.torch_dtype)
                video_context_mask = text_context_mask.to(device=self.device, dtype=torch.bool)
                if current_proprio is not None:
                    video_context, video_context_mask = self._append_proprio_to_context(
                        context=video_context, context_mask=video_context_mask,
                        proprio=current_proprio.to(device=self.device, dtype=self.torch_dtype),
                    )
                _, video_kv = self._video_forward_with_source_kv(
                    latents_video=first_frame_latents.to(device=self.device, dtype=self.torch_dtype),
                    timestep_video=torch.zeros(
                        first_frame_latents.shape[0], device=self.device, dtype=self.torch_dtype,
                    ),
                    context=video_context, context_mask=video_context_mask,
                    fuse_vae_embedding_in_latents=True, return_prediction=False,
                )
            patch_h, patch_w = map(int, self.video_expert.patch_size[1:])
            current_frame_tokens = (
                first_frame_latents.shape[-2] // patch_h
            ) * (first_frame_latents.shape[-1] // patch_w)
            if not isinstance(video_kv, dict) or any(
                not isinstance(video_kv.get(name), torch.Tensor)
                or video_kv[name].ndim != 3
                or video_kv[name].shape[1] != current_frame_tokens
                for name in ("k", "v")
            ):
                raise ValueError("Video-K/V action sources require exactly the current-frame token prefix.")
            source_kwargs["video_kv"] = video_kv
        if getattr(self.action_source_builder, "supports_action_padding", False):
            source_kwargs["action_is_pad"] = action_is_pad
        source_action = self.action_source_builder(
            first_frame_latents=first_frame_latents.to(device=self.device, dtype=self.torch_dtype),
            text_context=text_context.to(device=self.device, dtype=self.torch_dtype),
            text_context_mask=text_context_mask.to(device=self.device, dtype=torch.bool),
            action_horizon=int(action_horizon),
            current_proprio=None if current_proprio is None else current_proprio.to(device=self.device, dtype=self.torch_dtype),
            collect_diagnostics=collect_diagnostics,
            **source_kwargs,
        )
        if self.action_source_residual_noise_scale > 0.0:
            if residual_noise is not None:
                residual = torch.as_tensor(residual_noise, device=source_action.device, dtype=source_action.dtype)
                if tuple(residual.shape) != tuple(source_action.shape):
                    raise ValueError(
                        "`residual_noise` shape mismatch: "
                        f"got {tuple(residual.shape)}, expected {tuple(source_action.shape)}"
                    )
            else:
                residual = torch.randn(
                    source_action.shape,
                    generator=generator,
                    device=rand_device,
                    dtype=torch.float32,
                ).to(device=source_action.device, dtype=source_action.dtype)
            source_action = source_action + self.action_source_residual_noise_scale * residual
        if self.action_source_stop_gradient:
            source_action = source_action.detach()
        return source_action

    def _build_gaussian_latent_source(
        self,
        *,
        batch_size: int,
        rand_device: str | torch.device,
        generator: Optional[torch.Generator] = None,
        seed: Optional[int] = None,
        explicit_source: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.action_source_mode != "gaussian_latent" or self.action_autoencoder is None:
            raise ValueError("Gaussian latent source requested outside gaussian_latent mode.")
        shape = (int(batch_size), 1, int(self.action_expert.action_dim))
        if explicit_source is not None:
            source = torch.as_tensor(
                explicit_source, device=self.device, dtype=self.torch_dtype
            )
            if tuple(source.shape) != shape:
                raise ValueError(
                    f"Gaussian latent source shape mismatch: got {tuple(source.shape)}, expected {shape}."
                )
            return source
        if generator is not None and seed is not None:
            raise ValueError("Provide either a Gaussian source generator or seed, not both.")
        if seed is not None:
            generator = torch.Generator(device=rand_device).manual_seed(int(seed))
        source = torch.randn(
            shape,
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        )
        source = source.mul(self.gaussian_source_std).add(self.gaussian_source_mean)
        return source.to(device=self.device, dtype=self.torch_dtype)

    @property
    def uses_latent_actions(self) -> bool:
        return self.action_source_mode in {"observation_latent", "gaussian_latent"}

    def _validate_latent_action_horizon(self, action_horizon: int) -> None:
        if self.action_autoencoder is None:
            raise ValueError("Latent action mode requires an action autoencoder.")
        if int(action_horizon) != self.action_autoencoder.pred_horizon:
            raise ValueError(
                "Latent-action mode requires the configured fixed action horizon "
                f"{self.action_autoencoder.pred_horizon}, got {action_horizon}."
            )


    def decode_action_latents(self, latents: torch.Tensor) -> torch.Tensor:
        if self.action_autoencoder is None:
            return latents
        return self.action_autoencoder.decode(latents)

    def _predict_action_noise_action_only(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_only(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload=self._action_context_payload(action_pre),
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload=self._action_context_payload(action_pre),
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    def _denoise_action_with_video_cache_tensor(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_cache_k: list[torch.Tensor],
        video_cache_v: list[torch.Tensor],
        action_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Tensor-only action denoise boundary used by torch.compile."""
        (
            action_tokens,
            _t,
            action_t_mod,
            action_context,
            action_context_mask,
            action_freqs,
        ) = self.action_expert.prepare(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        if self.action_direct_lp_cross_attention_mode == "xattn_off":
            action_context = None
            action_context_mask = None
        action_tokens = self.mot.forward_action_with_video_cache_tensor(
            action_tokens=action_tokens,
            action_freqs=action_freqs,
            action_t_mod=action_t_mod,
            action_context=action_context,
            action_context_mask=action_context_mask,
            video_cache_k=video_cache_k,
            video_cache_v=video_cache_v,
            action_attention_mask=action_attention_mask,
        )
        return self.action_expert.post(action_tokens)

    def rollout_action_latents_core(
        self,
        *,
        first_frame_latents: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        initial_action_latents: torch.Tensor,
        start_timestep: Optional[torch.Tensor] = None,
        num_inference_steps: int,
        sigma_shift: Optional[float] = None,
        proprio: Optional[torch.Tensor] = None,
        text_cfg_scale: float = 1.0,
        negative_context: Optional[torch.Tensor] = None,
        negative_context_mask: Optional[torch.Tensor] = None,
        video_cache_grad: bool = False,
        use_video_conditioning: bool = True,
        compile_action_infer: bool = False,
    ) -> torch.Tensor:
        del text_cfg_scale, negative_context, negative_context_mask
        use_video_conditioning = (
            use_video_conditioning and self.action_source_keep_video_conditioning
        )
        if compile_action_infer:
            if self.training or torch.is_grad_enabled() or video_cache_grad:
                raise ValueError(
                    "compile_action_infer=True is inference-only and requires a no-grad video cache."
                )
            if not use_video_conditioning:
                raise ValueError(
                    "compile_action_infer=True requires cached video conditioning."
                )
        if use_video_conditioning:
            if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
                raise ValueError("Action rollout requires `video_attention_mask_mode='first_frame_causal'`.")
            if first_frame_latents.ndim != 5 or first_frame_latents.shape[2] != 1:
                raise ValueError(
                    "`first_frame_latents` must have shape [B,C,1,H,W], "
                    f"got {tuple(first_frame_latents.shape)}"
                )
        if initial_action_latents.ndim != 3:
            raise ValueError(
                f"`initial_action_latents` must be [B,T,D], got {tuple(initial_action_latents.shape)}"
            )
        batch_size = int(initial_action_latents.shape[0])
        if use_video_conditioning and first_frame_latents.shape[0] != batch_size:
            raise ValueError(
                "Batch mismatch between first_frame_latents and initial_action_latents: "
                f"{first_frame_latents.shape[0]} vs {batch_size}"
            )
        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        if context.shape[0] != batch_size or context_mask.shape[0] != batch_size:
            raise ValueError("Context batch size must match action rollout batch size.")
        if num_inference_steps <= 0:
            raise ValueError("`num_inference_steps` must be positive.")

        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )

        if use_video_conditioning:
            first_frame_latents = first_frame_latents.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        latents_action = initial_action_latents.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        video_kv_cache = None
        video_cache_k = None
        video_cache_v = None
        attention_mask = None
        action_attention_mask = None
        video_seq_len = 0
        if use_video_conditioning:
            grad_enabled = torch.is_grad_enabled() and bool(video_cache_grad)
            with torch.set_grad_enabled(grad_enabled):
                timestep_video = torch.zeros(
                    (batch_size,),
                    dtype=first_frame_latents.dtype,
                    device=self.device,
                )
                video_pre = self.video_expert.pre_dit(
                    x=first_frame_latents,
                    timestep=timestep_video,
                    context=context,
                    context_mask=context_mask,
                    action=None,
                    fuse_vae_embedding_in_latents=fuse_flag,
                )
                video_seq_len = int(video_pre["tokens"].shape[1])
                attention_mask = self._build_mot_attention_mask(
                    video_seq_len=video_seq_len,
                    action_seq_len=latents_action.shape[1],
                    video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                    device=video_pre["tokens"].device,
                )
                if compile_action_infer:
                    if not hasattr(self, "_prefill_video_cache_compiled"):
                        self._prefill_video_cache_compiled = torch.compile(
                            self.mot.prefill_video_cache_tensor,
                            mode="reduce-overhead",
                            fullgraph=True,
                        )
                    if not hasattr(self, "_denoise_action_with_video_cache_compiled"):
                        self._denoise_action_with_video_cache_compiled = torch.compile(
                            self._denoise_action_with_video_cache_tensor,
                            mode="reduce-overhead",
                            fullgraph=True,
                        )
                    action_attention_mask = attention_mask[video_seq_len:, :]
                    torch.compiler.cudagraph_mark_step_begin()
                    video_cache_k, video_cache_v = self._prefill_video_cache_compiled(
                        video_tokens=video_pre["tokens"],
                        video_freqs=video_pre["freqs"],
                        video_t_mod=video_pre["t_mod"],
                        video_context=video_pre["context"],
                        video_context_mask=video_pre["context_mask"],
                        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
                    )
                    # reduce-overhead returns CUDA-graph-owned buffers that are
                    # overwritten on replay; preserve this call's K/V explicitly.
                    video_cache_k = [cache.clone() for cache in video_cache_k]
                    video_cache_v = [cache.clone() for cache in video_cache_v]
                else:
                    video_kv_cache = self.mot.prefill_video_cache(
                        video_tokens=video_pre["tokens"],
                        video_freqs=video_pre["freqs"],
                        video_t_mod=video_pre["t_mod"],
                        video_context_payload={
                            "context": video_pre["context"],
                            "mask": video_pre["context_mask"],
                        },
                        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
                    )
            if not compile_action_infer and not video_cache_grad:
                video_kv_cache = [
                    {key: value.detach() for key, value in layer_cache.items()}
                    for layer_cache in video_kv_cache
                ]

        if start_timestep is None:
            infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=num_inference_steps,
                device=self.device,
                dtype=latents_action.dtype,
                shift_override=sigma_shift,
            )
        else:
            infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_partial_inference_schedule(
                num_inference_steps=num_inference_steps,
                start_timestep=start_timestep.to(device=self.device, dtype=latents_action.dtype),
                device=self.device,
                dtype=latents_action.dtype,
            )

        for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
            if step_t_action.ndim == 0:
                timestep_action = step_t_action.expand(batch_size).to(dtype=latents_action.dtype, device=self.device)
            else:
                timestep_action = step_t_action.to(dtype=latents_action.dtype, device=self.device)
                if timestep_action.shape[0] == 1 and batch_size > 1:
                    timestep_action = timestep_action.expand(batch_size)
            if use_video_conditioning:
                if compile_action_infer:
                    torch.compiler.cudagraph_mark_step_begin()
                    pred_action = self._denoise_action_with_video_cache_compiled(
                        latents_action=latents_action,
                        timestep_action=timestep_action,
                        context=context,
                        context_mask=context_mask,
                        video_cache_k=video_cache_k,
                        video_cache_v=video_cache_v,
                        action_attention_mask=action_attention_mask,
                    )
                else:
                    pred_action = self._predict_action_noise_with_cache(
                        latents_action=latents_action,
                        timestep_action=timestep_action,
                        context=context,
                        context_mask=context_mask,
                        video_kv_cache=video_kv_cache,
                        attention_mask=attention_mask,
                        video_seq_len=video_seq_len,
                    )
            else:
                pred_action = self._predict_action_noise_action_only(
                    latents_action=latents_action,
                    timestep_action=timestep_action,
                    context=context,
                    context_mask=context_mask,
                )
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
        return latents_action

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        compile_action_infer: bool = False,
    ) -> dict[str, Any]:
        del negative_prompt
        self.eval()
        if self.uses_latent_actions:
            self._validate_latent_action_horizon(int(action_horizon))
        if self.action_source_keep_video_conditioning and str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_action` requires `video_attention_mask_mode='first_frame_causal'."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [B,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        batch_size = int(input_image.shape[0])
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 2 or proprio.shape[0] != batch_size:
                raise ValueError(f"`proprio` must be [D] or [B,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = None
        if self.action_source_mode == "gaussian":
            latents_action = torch.randn(
                (batch_size, action_horizon, self.action_expert.action_dim),
                generator=generator,
                device=rand_device,
                dtype=torch.float32,
            ).to(device=self.device, dtype=self.torch_dtype)
        elif self.action_source_mode == "gaussian_latent":
            latents_action = self._build_gaussian_latent_source(
                batch_size=batch_size,
                rand_device=rand_device,
                generator=generator,
            )

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            if context.shape[0] != batch_size or context_mask.shape[0] != batch_size:
                raise ValueError("Context batch size must match input_image batch size.")
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)

        if self.action_source_mode in {"observation", "observation_latent"}:
            source_horizon = 1 if self.uses_latent_actions else int(action_horizon)
            latents_action = self._build_observation_action_source(
                first_frame_latents=first_frame_latents,
                text_context=context,
                text_context_mask=context_mask,
                action_horizon=source_horizon,
                current_proprio=proprio,
                rand_device=rand_device,
                generator=generator,
            )

        action_flow = self.rollout_action_latents_core(
            first_frame_latents=first_frame_latents,
            context=context,
            context_mask=context_mask,
            initial_action_latents=latents_action,
            start_timestep=None,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            proprio=proprio,
            text_cfg_scale=text_cfg_scale,
            video_cache_grad=False,
            use_video_conditioning=self.action_source_keep_video_conditioning,
            compile_action_infer=compile_action_infer,
        )
        action = self.decode_action_latents(action_flow).detach().to(device="cpu", dtype=torch.float32)
        if action.shape[0] == 1:
            action = action[0]
        return {"action": action}

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu")
        checkpoint_video_conditioning = bool(
            payload.get("action_conditioning", {}).get("keep_video_conditioning", True)
        )
        # Preserve the historical raw Gaussian/observation warm-start path;
        # latent D checkpoints and same-source reloads must match the ablation.
        same_source = payload.get("action_source_mode") == self.action_source_mode
        has_conditioning_contract = "keep_video_conditioning" in payload.get(
            "action_conditioning", {}
        )
        if (
            self.uses_latent_actions or (same_source and has_conditioning_contract)
        ) and checkpoint_video_conditioning != self.action_source_keep_video_conditioning:
            raise ValueError(
                "Action video-conditioning checkpoint mismatch: "
                f"checkpoint={checkpoint_video_conditioning}, "
                f"model={self.action_source_keep_video_conditioning}."
            )
        canonical_weights = (
            payload.get("checkpoint_schema") == "fastwam-scientific-weights-v1"
        )
        if canonical_weights:
            manifest = payload.get("inference_component_manifest")
            if not isinstance(manifest, dict):
                raise ValueError("Canonical scientific checkpoint lacks component manifest.")
            expected_required = {
                "mot": True,
                "proprio_encoder": self.proprio_encoder is not None,
                "action_source_builder": self.action_source_builder is not None,
                "action_autoencoder": self.action_autoencoder is not None,
            }
            for name, required in expected_required.items():
                entry = manifest.get(name)
                if not isinstance(entry, dict) or bool(entry.get("required")) != required:
                    raise ValueError(
                        "Canonical inference component contract mismatch for "
                        f"{name}: checkpoint={entry}, expected_required={required}."
                    )
        if self.action_source_builder is not None:
            checkpoint_source_metadata = payload.get("action_source_metadata")
            if checkpoint_source_metadata is None:
                if self.action_source_builder_type != LEGACY_POOLED_V1:
                    raise ValueError(
                        "Observation checkpoint is missing action_source_metadata and is therefore "
                        "backward-compatible only with builder_type=legacy_pooled_v1."
                    )
            else:
                checkpoint_builder_type = checkpoint_source_metadata.get("builder_type")
                if checkpoint_builder_type != self.action_source_builder_type:
                    raise ValueError(
                        "Observation source-builder checkpoint mismatch: "
                        f"checkpoint={checkpoint_builder_type!r}, model={self.action_source_builder_type!r}."
                    )
                expected_source_metadata = source_builder_checkpoint_metadata(
                    self.action_source_builder_type,
                    self.action_source_builder,
                    mode=self.action_source_mode,
                    output_tokens=self.action_source_output_tokens,
                    output_dim=int(self.action_expert.action_dim),
                )
                if checkpoint_source_metadata != expected_source_metadata:
                    raise ValueError(
                        "Observation source-builder metadata mismatch: "
                        f"checkpoint={checkpoint_source_metadata}, model={expected_source_metadata}."
                    )
        checkpoint_representation = payload.get("action_representation")
        if self.uses_latent_actions:
            if checkpoint_representation != "latent" or "action_autoencoder" not in payload:
                raise ValueError(
                    "Cannot load a raw or legacy FastWAM checkpoint into observation_latent mode. "
                    "Initialize Arm D from the configured ActionDiT backbone or load an Arm D checkpoint."
                )
            checkpoint_source_mode = payload.get("action_source_mode")
            if checkpoint_source_mode is not None and checkpoint_source_mode != self.action_source_mode:
                raise ValueError(
                    "Latent-action checkpoint source-mode mismatch: "
                    f"checkpoint={checkpoint_source_mode}, model={self.action_source_mode}."
                )
            if self.action_source_mode == "gaussian_latent":
                expected_contract = {
                    "mean": self.gaussian_source_mean,
                    "std": self.gaussian_source_std,
                    "seed_base": self.gaussian_source_seed_base,
                    "statistics_checksum": self.gaussian_source_statistics_checksum,
                }
                if payload.get("gaussian_source_contract") != expected_contract:
                    raise ValueError("Gaussian latent source contract mismatch in checkpoint.")
        elif checkpoint_representation == "latent" or "action_autoencoder" in payload:
            raise ValueError("Cannot load a latent-action checkpoint into a raw-action FastWAM model.")
        if "mot" in payload:
            incompat = self.mot.load_state_dict(
                payload["mot"], strict=canonical_weights
            )
            if not canonical_weights and (incompat.missing_keys or incompat.unexpected_keys):
                logger.warning(
                    "MoT checkpoint mismatch: missing=%s, unexpected=%s",
                    incompat.missing_keys,
                    incompat.unexpected_keys,
                )
        elif "dit" in payload:
            logger.warning("Loading legacy `dit` checkpoint into video expert only.")
            self.video_expert.load_state_dict(payload["dit"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing both `mot` and `dit` keys: {path}")
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            elif canonical_weights:
                raise ValueError("Canonical checkpoint is missing proprio_encoder weights.")
            else:
                logger.warning("Checkpoint has no `proprio_encoder` weights; keeping current `proprio_encoder` params.")
        elif "proprio_encoder" in payload:
            logger.warning("Checkpoint contains `proprio_encoder` weights but current model has `proprio_dim=None`; ignoring.")

        if self.action_source_builder is not None:
            if "action_source_builder" in payload:
                self.action_source_builder.load_state_dict(payload["action_source_builder"], strict=True)
            elif canonical_weights:
                raise ValueError("Canonical checkpoint is missing action_source_builder weights.")
            else:
                logger.warning("Checkpoint has no `action_source_builder` weights; observation source builder is newly initialized.")
        elif "action_source_builder" in payload:
            logger.warning(
                "Checkpoint contains `action_source_builder` weights but current action source has no builder; "
                "ignoring builder-prefixed keys."
            )

        if self.action_autoencoder is not None:
            if "action_autoencoder" not in payload:
                raise ValueError("Checkpoint is missing action_autoencoder weights.")
            expected_ae_metadata = self.action_autoencoder.checkpoint_metadata()
            checkpoint_ae_metadata = payload.get("action_autoencoder_metadata")
            if checkpoint_ae_metadata is None:
                if self.action_autoencoder.decoder_type != LEGACY_MLP_DECODER_V1:
                    raise ValueError(
                        "Checkpoint has no action_autoencoder_metadata and can only "
                        "be loaded with decoder_type='mlp_v1'."
                    )
            elif checkpoint_ae_metadata != expected_ae_metadata:
                raise ValueError(
                    "Action-autoencoder checkpoint architecture mismatch: "
                    f"checkpoint={checkpoint_ae_metadata}, "
                    f"model={expected_ae_metadata}."
                )
            self.action_autoencoder.load_state_dict(payload["action_autoencoder"], strict=True)

        layout_contract = payload.get("inference_parameter_layout")
        if canonical_weights:
            if not isinstance(layout_contract, dict):
                raise ValueError("Canonical scientific checkpoint lacks inference parameter layout metadata.")
            self._materialize_inference_parameter_layout(layout_contract)

        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload
