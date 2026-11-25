"""VITA-style deterministic action autoencoder for latent action flow."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from .action_decoder_temporal import (
    TEMPORAL_UPSAMPLE_DECODER_V1,
    TemporalUpsampleActionDecoder,
)


LEGACY_MLP_DECODER_V1 = "mlp_v1"
SUPPORTED_ACTION_DECODERS = frozenset(
    {LEGACY_MLP_DECODER_V1, TEMPORAL_UPSAMPLE_DECODER_V1}
)


def _init_encoder_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv1d)):
        nn.init.orthogonal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class VitaActionEncoder(nn.Module):
    """Encode one fixed-horizon action chunk into a single latent vector."""

    def __init__(
        self,
        *,
        pred_horizon: int,
        action_dim: int,
        latent_dim: int,
        hidden_dim: int = 512,
        num_layers: int = 4,
    ):
        super().__init__()
        for name, value in {
            "pred_horizon": pred_horizon,
            "action_dim": action_dim,
            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
        }.items():
            if int(value) <= 0:
                raise ValueError(f"`{name}` must be positive, got {value}.")

        self.pred_horizon = int(pred_horizon)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)

        layers: list[nn.Module] = []
        in_channels = self.action_dim
        output_length = self.pred_horizon
        for _ in range(int(num_layers)):
            layers.extend(
                [
                    nn.Conv1d(in_channels, int(hidden_dim), kernel_size=5, stride=2, padding=2),
                    nn.ReLU(),
                ]
            )
            in_channels = int(hidden_dim)
            output_length = (output_length + 1) // 2
        self.encoder = nn.Sequential(*layers)
        self.latent_proj = nn.Linear(int(hidden_dim) * output_length, self.latent_dim)
        self.apply(_init_encoder_weights)

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        expected = (self.pred_horizon, self.action_dim)
        if actions.ndim != 3 or tuple(actions.shape[1:]) != expected:
            raise ValueError(
                "`actions` must be [B,pred_horizon,action_dim] with trailing shape "
                f"{expected}, got {tuple(actions.shape)}."
            )
        features = self.encoder(actions.transpose(1, 2))
        return self.latent_proj(features.flatten(1))


class _DecoderMLP(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VitaActionDecoder(nn.Module):
    """Decode a single action latent into one fixed-horizon action chunk."""

    architecture_type = LEGACY_MLP_DECODER_V1

    def __init__(
        self,
        *,
        pred_horizon: int,
        action_dim: int,
        latent_dim: int,
        hidden_dim: int = 512,
        num_layers: int = 4,
    ):
        super().__init__()
        for name, value in {
            "pred_horizon": pred_horizon,
            "action_dim": action_dim,
            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
        }.items():
            if int(value) <= 0:
                raise ValueError(f"`{name}` must be positive, got {value}.")

        self.pred_horizon = int(pred_horizon)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        hidden_dim = int(hidden_dim)

        self.input_proj = nn.Linear(self.latent_dim, hidden_dim)
        self.layers = nn.ModuleList([_DecoderMLP(hidden_dim) for _ in range(int(num_layers))])
        self.output_proj = nn.Linear(hidden_dim, self.pred_horizon * self.action_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        if latents.ndim == 3:
            if latents.shape[1] != 1:
                raise ValueError(
                    f"Latent action tokens must have sequence length 1, got {tuple(latents.shape)}."
                )
            latents = latents[:, 0]
        if latents.ndim != 2 or latents.shape[1] != self.latent_dim:
            raise ValueError(
                f"`latents` must be [B,{self.latent_dim}] or [B,1,{self.latent_dim}], "
                f"got {tuple(latents.shape)}."
            )
        x = self.input_proj(latents)
        for layer in self.layers:
            x = layer(x)
        return self.output_proj(x).view(-1, self.pred_horizon, self.action_dim)


class VitaActionAutoencoder(nn.Module):
    """Container exposing VITA-style action encoder and decoder modules."""

    def __init__(
        self,
        *,
        pred_horizon: int,
        action_dim: int,
        latent_dim: int,
        encoder_hidden_dim: int = 512,
        decoder_hidden_dim: int = 512,
        encoder_num_layers: int = 4,
        decoder_num_layers: int = 4,
        decoder_type: str = LEGACY_MLP_DECODER_V1,
        temporal_decoder_seed_length: int | None = None,
        temporal_decoder_channels: Sequence[int] | None = None,
        temporal_decoder_norm_groups: int | None = None,
    ):
        super().__init__()
        self.pred_horizon = int(pred_horizon)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.decoder_type = str(decoder_type).strip().lower()
        if self.decoder_type not in SUPPORTED_ACTION_DECODERS:
            raise ValueError(
                f"Unsupported action_autoencoder.decoder_type={self.decoder_type!r}; "
                f"expected one of {sorted(SUPPORTED_ACTION_DECODERS)}."
            )
        self.encoder = VitaActionEncoder(
            pred_horizon=self.pred_horizon,
            action_dim=self.action_dim,
            latent_dim=self.latent_dim,
            hidden_dim=int(encoder_hidden_dim),
            num_layers=int(encoder_num_layers),
        )
        temporal_values = {
            "temporal_decoder_seed_length": temporal_decoder_seed_length,
            "temporal_decoder_channels": temporal_decoder_channels,
            "temporal_decoder_norm_groups": temporal_decoder_norm_groups,
        }
        if self.decoder_type == LEGACY_MLP_DECODER_V1:
            configured_temporal = [
                name for name, value in temporal_values.items() if value is not None
            ]
            if configured_temporal:
                raise ValueError(
                    "Temporal decoder options cannot be used with decoder_type="
                    f"{LEGACY_MLP_DECODER_V1!r}: {configured_temporal}."
                )
            self.decoder = VitaActionDecoder(
                pred_horizon=self.pred_horizon,
                action_dim=self.action_dim,
                latent_dim=self.latent_dim,
                hidden_dim=int(decoder_hidden_dim),
                num_layers=int(decoder_num_layers),
            )
        else:
            missing_temporal = [
                name for name, value in temporal_values.items() if value is None
            ]
            if missing_temporal:
                raise ValueError(
                    f"decoder_type={TEMPORAL_UPSAMPLE_DECODER_V1!r} requires "
                    f"{missing_temporal}."
                )
            self.decoder = TemporalUpsampleActionDecoder(
                pred_horizon=self.pred_horizon,
                action_dim=self.action_dim,
                latent_dim=self.latent_dim,
                seed_length=int(temporal_decoder_seed_length),
                channels=temporal_decoder_channels,
                norm_groups=int(temporal_decoder_norm_groups),
            )

    def checkpoint_metadata(self) -> dict[str, object]:
        decoder_config = (
            self.decoder.config_dict()
            if isinstance(self.decoder, TemporalUpsampleActionDecoder)
            else {}
        )
        return {
            "version": 1,
            "encoder_type": "vita_conv1d_v1",
            "decoder_type": self.decoder_type,
            "decoder_config": decoder_config,
            "pred_horizon": self.pred_horizon,
            "action_dim": self.action_dim,
            "latent_dim": self.latent_dim,
        }

    def encode(
        self,
        actions: torch.Tensor,
        action_is_pad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if action_is_pad is not None:
            if action_is_pad.ndim != 2 or action_is_pad.shape != actions.shape[:2]:
                raise ValueError(
                    "`action_is_pad` must match action batch/horizon dimensions, got "
                    f"{tuple(action_is_pad.shape)} vs {tuple(actions.shape[:2])}."
                )
            actions = actions.masked_fill(action_is_pad.to(device=actions.device).unsqueeze(-1), 0.0)
        return self.encoder(actions).unsqueeze(1)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder(latents)

    def forward(
        self,
        actions: torch.Tensor,
        action_is_pad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.decode(self.encode(actions, action_is_pad=action_is_pad))
