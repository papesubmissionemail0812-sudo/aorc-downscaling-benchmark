"""Loss functions for the downscaling framework.

All callables accept ``(pred, target)`` and return a scalar tensor.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Standard pixel losses ────────────────────────────────────────────────────

class MSELoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(pred, target)


class MAELoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(pred, target)


# ─── Perceptual (VGG-16 feature-matching) loss ───────────────────────────────

class PerceptualLoss(nn.Module):
    """VGG-16 feature-matching loss on relu2_2 and relu3_3.

    Single-channel inputs are repeated to 3 channels, then normalised to
    the ImageNet range expected by the pretrained VGG.
    """

    _IMAGENET_MEAN = [0.485, 0.456, 0.406]
    _IMAGENET_STD  = [0.229, 0.224, 0.225]

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights

        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        self.slice1 = nn.Sequential(*list(vgg.children())[:9])   # → relu2_2
        self.slice2 = nn.Sequential(*list(vgg.children())[9:16]) # → relu3_3
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

        self.register_buffer(
            "mean", torch.tensor(self._IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer(
            "std", torch.tensor(self._IMAGENET_STD).view(1, 3, 1, 1))

        self._current_device: torch.device | None = None

    def train(self, mode: bool = True):
        """VGG stays in eval mode permanently."""
        return super().train(False)

    def _ensure_device(self, device: torch.device) -> None:
        """Lazily migrate VGG weights + buffers to *device* on first call."""
        if self._current_device != device:
            self.to(device)
            self._current_device = device

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self._ensure_device(pred.device)
        p = self._prep(pred)
        t = self._prep(target)
        f1_p = self.slice1(p);  f1_t = self.slice1(t)
        f2_p = self.slice2(f1_p);  f2_t = self.slice2(f1_t)
        return F.mse_loss(f1_p, f1_t) + F.mse_loss(f2_p, f2_t)


# ─── Adversarial loss ─────────────────────────────────────────────────────────

class AdversarialLoss(nn.Module):
    """Supports ``'hinge'`` and ``'wgan'`` modes."""

    def __init__(self, mode: str = "hinge") -> None:
        super().__init__()
        assert mode in ("hinge", "wgan"), f"Unknown mode '{mode}'"
        self.mode = mode

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """For the generator step, pred = D(G(z)), target is unused."""
        if self.mode == "hinge":
            return -pred.mean()
        return -pred.mean()  # WGAN generator loss is identical in form


# ─── Frequency (Fourier-space) loss ──────────────────────────────────────────

class FrequencyLoss(nn.Module):
    """MSE in Fourier space, weighted to penalise high-frequency errors."""

    def __init__(self, weight_power: float = 2.0) -> None:
        super().__init__()
        self.weight_power = weight_power
        self._freq_weight: torch.Tensor | None = None

    def _get_weight(self, H: int, W: int,
                    device: torch.device) -> torch.Tensor:
        if (self._freq_weight is not None
                and self._freq_weight.shape[-2:] == (H, W)
                and self._freq_weight.device == device):
            return self._freq_weight
        fy = torch.fft.fftfreq(H, device=device).unsqueeze(1)
        fx = torch.fft.fftfreq(W, device=device).unsqueeze(0)
        freq_mag = (fy ** 2 + fx ** 2).sqrt()
        w = (1.0 + freq_mag) ** self.weight_power
        self._freq_weight = w
        return w

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Cast to float32 to avoid fp16 overflow (amplitudes^2 exceed float16 max)
        p32 = pred.float()
        t32 = target.float()
        fft_p = torch.fft.fft2(p32)
        fft_t = torch.fft.fft2(t32)
        w = self._get_weight(p32.shape[-2], p32.shape[-1], p32.device)
        return ((fft_p - fft_t).abs().pow(2) * w).mean()


# ─── Precipitation-specific loss ─────────────────────────────────────────────

class PrecipitationLoss(nn.Module):
    """MSE + extra penalty on wet pixels (above *threshold* in normalised
    log1p space)."""

    def __init__(self, threshold: float = 0.1, lambda_wet: float = 2.0) -> None:
        super().__init__()
        self.threshold = threshold
        self.lambda_wet = lambda_wet

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        base = F.mse_loss(pred, target)
        wet_mask = (target > self.threshold).float()
        wet = F.mse_loss(pred * wet_mask, target * wet_mask)
        return base + self.lambda_wet * wet
