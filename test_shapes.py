#!/usr/bin/env python
"""Smoke-test that verifies all three models can do a forward pass + loss +
inference on synthetic data (no dataset needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _make_batch(bs: int = 2, device: str = "cpu") -> dict[str, torch.Tensor]:
    return {
        "input":    torch.randn(bs, 2, 512, 512, device=device),
        "target":   torch.randn(bs, 1, 512, 512, device=device),
        "y":        torch.randn(bs, 1, 512, 512, device=device),
        "y_hat":    torch.randn(bs, 1, 512, 512, device=device),
        "residual": torch.randn(bs, 1, 512, 512, device=device),
    }


def test_unet():
    from scripts.models import build_model

    cfg = {
        "model": {"name": "unet", "in_channels": 2, "out_channels": 1,
                  "features": [32, 64], "mode": "residual"},
        "losses": {"mse": 1.0},
    }
    model = build_model(cfg)
    batch = _make_batch()

    pred = model(batch)
    assert pred.shape == (2, 1, 512, 512), f"UNet pred shape: {pred.shape}"

    losses = model.compute_loss(batch, pred)
    assert "total" in losses

    y_pred = model.get_prediction(batch)
    assert y_pred.shape == (2, 1, 512, 512)

    print(f"  UNet OK — pred {tuple(pred.shape)}, loss={losses['total']:.4f}")


def test_cgan():
    from scripts.models import build_model

    cfg = {
        "model": {"name": "cgan", "in_channels": 2, "out_channels": 1,
                  "mode": "residual",
                  "generator": {"num_feat": 16, "num_block": 2, "num_grow_ch": 8},
                  "discriminator": {"num_in_ch": 1},
                  "lambda_pixel": 1.0, "lambda_perceptual": 0.0,
                  "lambda_adversarial": 0.01},
        "training": {"lr": 1e-4},
        "losses": {},
    }
    model = build_model(cfg)
    batch = _make_batch()

    pred = model(batch)
    assert pred.shape == (2, 1, 512, 512), f"cGAN pred shape: {pred.shape}"

    losses = model.training_step(batch)
    assert "total" in losses

    y_pred = model.get_prediction(batch)
    assert y_pred.shape == (2, 1, 512, 512)

    print(f"  cGAN OK — pred {tuple(pred.shape)}, g_loss={losses['g_total']:.4f}")


def test_diffusion():
    from scripts.models import build_model

    cfg = {
        "model": {"name": "diffusion",
                  "out_channels": 1, "cond_channels": 1,
                  "img_resolution": [64, 64],
                  "sigma_data": 1.0, "sigma_min": 0.002,
                  "sigma_max": 80.0, "rho": 7,
                  "n_sampling_steps": 3, "n_eval_samples": 1,
                  "model_channels": 32, "channel_mult": [1, 2],
                  "num_blocks": 1, "attn_resolutions": [8],
                  "dropout": 0.0},
        "losses": {},
    }
    model = build_model(cfg)
    batch = {
        "input":    torch.randn(2, 2, 64, 64),
        "target":   torch.randn(2, 1, 64, 64),
        "y":        torch.randn(2, 1, 64, 64),
        "y_hat":    torch.randn(2, 1, 64, 64),
        "residual": torch.randn(2, 1, 64, 64),
    }

    loss = model(batch)
    assert loss.dim() == 0, f"Diffusion loss should be scalar, got {loss.shape}"
    losses = model.compute_loss(batch, loss)
    assert "total" in losses

    print(f"  Diffusion train OK — loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        y_pred = model.get_prediction(batch)
    assert y_pred.shape == (2, 1, 64, 64), f"Diffusion pred shape: {y_pred.shape}"
    print(f"  Diffusion sample OK — pred {tuple(y_pred.shape)}")


if __name__ == "__main__":
    print("Shape/forward-pass smoke test")
    print("=" * 50)

    test_unet()
    test_cgan()
    test_diffusion()

    print("=" * 50)
    print("All tests passed!")
