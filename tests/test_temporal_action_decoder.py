from __future__ import annotations

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from vita_wam.models.wan22.action_autoencoder import (
    LEGACY_MLP_DECODER_V1,
    VitaActionAutoencoder,
)
from vita_wam.models.wan22.action_decoder_temporal import (
    TEMPORAL_UPSAMPLE_DECODER_V1,
    TemporalUpsampleActionDecoder,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"


def _latent_source_config():
    return {
        "mode": "observation_latent",
        "residual_noise_scale": 0.0,
        "keep_video_conditioning": True,
        "stop_gradient": False,
        "builder_hidden_dim": 16,
        "builder_position_dim": 8,
    }


def _temporal_ae_config():
    return {
        "pred_horizon": 4,
        "action_dim": 3,
        "latent_dim": 8,
        "encoder_hidden_dim": 8,
        "decoder_hidden_dim": 8,
        "encoder_num_layers": 2,
        "decoder_num_layers": 2,
        "decoder_type": TEMPORAL_UPSAMPLE_DECODER_V1,
        "temporal_decoder_seed_length": 2,
        "temporal_decoder_channels": [8, 4],
        "temporal_decoder_norm_groups": 4,
        "reconstruction_loss_type": "l1",
        "reconstruction_weight": 0.5,
    }


def test_temporal_decoder_shape_layout_and_gradients():
    decoder = TemporalUpsampleActionDecoder(
        pred_horizon=32,
        action_dim=7,
        latent_dim=512,
        seed_length=2,
        channels=[256, 256, 192, 128, 64],
        norm_groups=8,
    )
    latent = torch.randn(2, 1, 512, requires_grad=True)
    actions = decoder(latent)

    assert actions.shape == (2, 32, 7)
    assert actions.is_contiguous()
    assert torch.isfinite(actions).all()
    actions.square().mean().backward()
    assert latent.grad is not None
    assert torch.isfinite(latent.grad).all()
    assert all(parameter.grad is not None for parameter in decoder.parameters())

    decoder.eval()
    with torch.no_grad():
        from_token = decoder(latent.detach())
        from_vector = decoder(latent.detach()[:, 0])
    torch.testing.assert_close(from_token, from_vector)


def test_autoencoder_selects_temporal_decoder_without_changing_contract():
    autoencoder = VitaActionAutoencoder(
        pred_horizon=4,
        action_dim=3,
        latent_dim=8,
        encoder_hidden_dim=8,
        encoder_num_layers=2,
        decoder_type=TEMPORAL_UPSAMPLE_DECODER_V1,
        temporal_decoder_seed_length=2,
        temporal_decoder_channels=[8, 4],
        temporal_decoder_norm_groups=4,
    )
    actions = torch.randn(2, 4, 3)

    latent = autoencoder.encode(actions)
    reconstruction = autoencoder.decode(latent)

    assert latent.shape == (2, 1, 8)
    assert reconstruction.shape == actions.shape
    assert isinstance(autoencoder.decoder, TemporalUpsampleActionDecoder)
    assert autoencoder.checkpoint_metadata()["decoder_type"] == TEMPORAL_UPSAMPLE_DECODER_V1


def test_legacy_decoder_remains_the_default_and_rejects_temporal_options():
    autoencoder = VitaActionAutoencoder(
        pred_horizon=4,
        action_dim=3,
        latent_dim=8,
        encoder_hidden_dim=8,
        decoder_hidden_dim=8,
        encoder_num_layers=2,
        decoder_num_layers=2,
    )
    assert autoencoder.decoder_type == LEGACY_MLP_DECODER_V1

    with pytest.raises(ValueError, match="Temporal decoder options"):
        VitaActionAutoencoder(
            pred_horizon=4,
            action_dim=3,
            latent_dim=8,
            decoder_type=LEGACY_MLP_DECODER_V1,
            temporal_decoder_seed_length=2,
        )


@pytest.mark.parametrize(
    ("seed_length", "channels", "message"),
    [
        (3, [8, 4], "divisible"),
        (2, [8, 4, 2], "expected 2"),
        (1, [8, 4], "expected 3"),
    ],
)
def test_temporal_decoder_rejects_invalid_temporal_pyramids(
    seed_length,
    channels,
    message,
):
    with pytest.raises(ValueError, match=message):
        TemporalUpsampleActionDecoder(
            pred_horizon=4,
            action_dim=3,
            latent_dim=8,
            seed_length=seed_length,
            channels=channels,
            norm_groups=4,
        )
