from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseDownscalingModel(ABC, nn.Module):
    """Abstract base that all downscaling models must implement so that
    train.py can treat them uniformly."""

    has_own_training_step: bool = False

    @abstractmethod
    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return a prediction tensor of shape (B, 1, H, W)."""

    @abstractmethod
    def compute_loss(
        self, batch: dict[str, torch.Tensor], pred: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return ``{'total': <scalar>, ...}`` with named sub-losses."""

    @abstractmethod
    def get_prediction(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Full inference, returning the predicted HR field (B, 1, H, W) in
        normalised space (including any residual → full-field conversion)."""

    def predict_mode(self) -> None:
        self.eval()
