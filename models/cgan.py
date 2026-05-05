"""cGAN model: RRDB generator (Real-ESRGAN style) + spectral-norm
UNet discriminator from basicsr.  Predicts residual; discriminator
sees the full reconstructed field.

Requires:  pip install basicsr
"""

from __future__ import annotations

import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

# basicsr 1.4.x imports torchvision.transforms.functional_tensor which was
# removed in recent torchvision.  Provide a shim so the import succeeds.
_SHIM = "torchvision.transforms.functional_tensor"
if _SHIM not in sys.modules:
    from torchvision.transforms import functional as _tvf
    sys.modules[_SHIM] = _tvf

from .base_model import BaseDownscalingModel


class CGANModel(BaseDownscalingModel):
    """GAN wrapper with its own two-optimizer training step."""

    has_own_training_step = True

    def __init__(self, config: dict) -> None:
        super().__init__()
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from basicsr.archs.discriminator_arch import UNetDiscriminatorSN

        mc = config["model"]
        gc = mc.get("generator", {})
        dc = mc.get("discriminator", {})

        self.generator = RRDBNet(
            num_in_ch=mc.get("in_channels", 2),
            num_out_ch=mc.get("out_channels", 1),
            num_feat=gc.get("num_feat", 64),
            num_block=gc.get("num_block", 23),
            num_grow_ch=gc.get("num_grow_ch", 32),
            scale=1,
        )
        self.discriminator = UNetDiscriminatorSN(
            num_in_ch=dc.get("num_in_ch", 1),
        )

        self.mode = mc.get("mode", "residual")
        self.lam_pixel = mc.get("lambda_pixel", 1.0)
        self.lam_perc  = mc.get("lambda_perceptual", 0.1)
        self.lam_adv   = mc.get("lambda_adversarial", 0.01)

        lr = config.get("training", {}).get("lr", 1e-4)
        self.opt_G = torch.optim.Adam(
            self.generator.parameters(), lr=lr, betas=(0.9, 0.99)
        )
        self.opt_D = torch.optim.Adam(
            self.discriminator.parameters(), lr=lr, betas=(0.9, 0.99)
        )

        self._loss_cache: dict[str, torch.Tensor] = {}

    # ── BaseDownscalingModel interface ────────────────────────────────────

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.generator(batch["input"])

    def compute_loss(
        self, batch: dict[str, torch.Tensor], pred: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return self._loss_cache

    def get_prediction(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        pred = self.generator(batch["input"])
        if self.mode == "residual":
            return pred + batch["y_hat"]
        return pred

    # ── GAN training step (called by train.py) ───────────────────────────

    def training_step(
        self, batch: dict[str, torch.Tensor], scaler=None,
        use_amp: bool = False,
    ) -> dict[str, torch.Tensor]:
        from scripts.losses import build_loss_fn

        target_res = batch["residual"] if self.mode == "residual" else batch["y"]
        y_real = batch["y"]
        device = y_real.device

        # ── Generator forward (under autocast) ───────────────────────────
        with torch.amp.autocast("cuda", enabled=use_amp):
            pred_res = self.generator(batch["input"])
            y_fake = pred_res + batch["y_hat"] if self.mode == "residual" else pred_res

        # ── (1) Update Discriminator ─────────────────────────────────────
        for p in self.discriminator.parameters():
            p.requires_grad_(True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            d_real = self.discriminator(y_real)
            d_fake = self.discriminator(y_fake.detach())
            loss_d = (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())

        self.opt_D.zero_grad()
        if scaler is not None:
            scaler.scale(loss_d).backward()
            scaler.step(self.opt_D)
        else:
            loss_d.backward()
            self.opt_D.step()

        # ── (2) Update Generator ─────────────────────────────────────────
        for p in self.discriminator.parameters():
            p.requires_grad_(False)

        with torch.amp.autocast("cuda", enabled=use_amp):
            d_fake_for_g = self.discriminator(y_fake)
            loss_adv  = -d_fake_for_g.mean()
            loss_pix  = F.l1_loss(pred_res, target_res)

            loss_perc = torch.tensor(0.0, device=device)
            if self.lam_perc > 0:
                perc_fn = build_loss_fn("perceptual")
                loss_perc = perc_fn(y_fake, y_real)

            loss_g = (
                self.lam_pixel * loss_pix
                + self.lam_perc * loss_perc
                + self.lam_adv * loss_adv
            )

        self.opt_G.zero_grad()
        if scaler is not None:
            scaler.scale(loss_g).backward()
            scaler.step(self.opt_G)
        else:
            loss_g.backward()
            self.opt_G.step()

        losses = {
            "total": loss_g.detach(),
            "g_total": loss_g.detach(),
            "d_total": loss_d.detach(),
            "pixel": loss_pix.detach(),
            "perceptual": loss_perc.detach(),
            "adversarial": loss_adv.detach(),
        }
        self._loss_cache = losses
        return losses
