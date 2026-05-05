"""CorrDiff-style diffusion model: EDM diffusion trained on UNet residuals.

The frozen UNet provides y_hat; the diffusion learns p(y - y_hat | y_hat).
At inference: prediction = unet(x) + diffusion_sample(cond=unet(x)).

Reference: Mardani et al. 2023 "Residual Corrective Diffusion Modeling for
           Km-scale Atmospheric Downscaling" (CorrDiff, NeurIPS 2023).
"""

from __future__ import annotations

import numpy as np
import torch

from .base_model import BaseDownscalingModel
from .diffusion import EDMPrecond, EDMLoss
from .unet import UNetModel


class CorrDiffModel(BaseDownscalingModel):
    has_own_training_step = False

    def __init__(self, config: dict) -> None:
        super().__init__()
        mc = config["model"]

        # ── Frozen U-Net ──────────────────────────────────────────────────
        self.unet = self._load_frozen_unet(mc["unet_checkpoint"])

        # ── EDM diffusion backbone ────────────────────────────────────────
        self.sigma_min  = mc.get("sigma_min", 0.002)
        self.sigma_max  = mc.get("sigma_max", 80.0)
        self.sigma_data = mc.get("sigma_data", 1.0)
        self.rho        = mc.get("rho", 7)
        self.n_steps    = mc.get("n_sampling_steps", 50)
        self.n_eval     = mc.get("n_eval_samples", 1)

        self.net = EDMPrecond(
            img_resolution=mc.get("img_resolution", (512, 512)),
            cond_channels=1,   # y_hat_unet channel
            out_channels=1,    # residual channel
            sigma_min=self.sigma_min,
            sigma_max=self.sigma_max,
            sigma_data=self.sigma_data,
            model_channels=mc.get("model_channels", 128),
            channel_mult=mc.get("channel_mult", [1, 2, 3, 4]),
            num_blocks=mc.get("num_blocks", 2),
            attn_resolutions=mc.get("attn_resolutions", [32, 16, 8]),
            dropout=mc.get("dropout", 0.10),
        )
        self.loss_fn = EDMLoss(sigma_data=self.sigma_data)

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _load_frozen_unet(ckpt_path: str) -> UNetModel:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        unet = UNetModel(ckpt["config"])
        unet.load_state_dict(ckpt["model_state_dict"])
        unet.eval()
        for p in unet.parameters():
            p.requires_grad_(False)
        return unet

    @torch.no_grad()
    def _unet_prediction(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run the frozen U-Net; returns full prediction in normalised space."""
        return self.unet.get_prediction(batch)

    # ── BaseDownscalingModel interface ────────────────────────────────────

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Training forward: returns the scalar EDM loss on the UNet residual."""
        y_hat_unet = self._unet_prediction(batch)          # (B,1,H,W) no-grad
        unet_residual = batch["y"] - y_hat_unet            # what U-Net missed
        return self.loss_fn(self.net, unet_residual, y_hat_unet)

    def compute_loss(
        self, batch: dict[str, torch.Tensor], pred: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return {"total": pred, "edm": pred}

    def get_prediction(
        self,
        batch: dict[str, torch.Tensor],
        n_samples: int | None = None,
        return_separate: bool = False,
    ) -> torch.Tensor:
        """Heun sampler (EDM Algorithm 1) on the residual; adds U-Net output."""
        if n_samples is None:
            n_samples = self.n_eval

        y_hat_unet = self._unet_prediction(batch)      # (B,1,H,W)
        B, C, H, W = y_hat_unet.shape
        device = y_hat_unet.device

        steps = torch.arange(self.n_steps, dtype=torch.float64, device=device)
        t_steps = (
            self.sigma_max ** (1 / self.rho)
            + steps / (self.n_steps - 1)
            * (self.sigma_min ** (1 / self.rho) - self.sigma_max ** (1 / self.rho))
        ) ** self.rho
        t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])

        preds = []
        for _ in range(n_samples):
            x = torch.randn(B, 1, H, W, device=device, dtype=torch.float64)
            x = x * t_steps[0]

            for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
                x_cur = x
                denoised = self.net(
                    x_cur.float(), t_cur.float().expand(B), y_hat_unet
                ).to(torch.float64)
                d_cur = (x_cur - denoised) / t_cur
                x_next = x_cur + (t_next - t_cur) * d_cur

                if i < self.n_steps - 1 and t_next > 0:
                    denoised2 = self.net(
                        x_next.float(), t_next.float().expand(B), y_hat_unet
                    ).to(torch.float64)
                    d_prime = (x_next - denoised2) / t_next
                    x_next = x_cur + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)

                x = x_next

            # residual sample → full prediction
            preds.append((y_hat_unet + x.float()))

        stacked = torch.stack(preds)   # (K, B, 1, H, W)
        if return_separate:
            return stacked
        return stacked.mean(dim=0)
