"""U-Net architecture adapted from xdownscale (Dong et al. style encoder–decoder
with skip connections).  Predicts the *residual* (y − y_hat) and adds the
bicubic baseline back at inference.

Reference: https://github.com/manmeet3591/xdownscale
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_model import BaseDownscalingModel


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    """Plain U-Net encoder–decoder with skip connections."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        features: list[int] | None = None,
    ) -> None:
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)

        ch = in_channels
        for f in features:
            self.downs.append(DoubleConv(ch, f))
            ch = f

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(f * 2, f))

        self.head = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x)
            skip = skips[i // 2]
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            x = torch.cat([skip, x], dim=1)
            x = self.ups[i + 1](x)

        return self.head(x)


class UNetModel(BaseDownscalingModel):
    """Wrapper that conforms to :class:`BaseDownscalingModel`."""

    has_own_training_step = False

    def __init__(self, config: dict) -> None:
        super().__init__()
        mc = config["model"]
        self.mode = mc.get("mode", "residual")
        self.net = UNet(
            in_channels=mc.get("in_channels", 2),
            out_channels=mc.get("out_channels", 1),
            features=mc.get("features", [64, 128, 256, 512]),
        )
        self._loss_weights = config.get("losses", {})

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.net(batch["input"])

    def compute_loss(
        self, batch: dict[str, torch.Tensor], pred: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        from scripts.losses import build_loss_fn

        target = batch["residual"] if self.mode == "residual" else batch["y"]
        losses: dict[str, torch.Tensor] = {}
        total = torch.tensor(0.0, device=pred.device)

        for name, weight in self._loss_weights.items():
            if weight == 0:
                continue
            fn = build_loss_fn(name)
            val = fn(pred, target)
            losses[name] = val
            total = total + weight * val

        if not losses:
            total = F.mse_loss(pred, target)
            losses["mse"] = total

        losses["total"] = total
        return losses

    def get_prediction(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        pred = self.forward(batch)
        if self.mode == "residual":
            return pred + batch["y_hat"]
        return pred
