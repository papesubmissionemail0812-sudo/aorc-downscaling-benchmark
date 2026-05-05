from .losses import (
    MSELoss,
    MAELoss,
    PerceptualLoss,
    AdversarialLoss,
    FrequencyLoss,
    PrecipitationLoss,
)

_REGISTRY: dict[str, type] = {
    "mse": MSELoss,
    "mae": MAELoss,
    "l1": MAELoss,
    "perceptual": PerceptualLoss,
    "adversarial": AdversarialLoss,
    "frequency": FrequencyLoss,
    "precipitation": PrecipitationLoss,
}

_CACHE: dict[str, object] = {}


def build_loss_fn(name: str, **kwargs):
    """Return a (cached) loss instance by name."""
    key = (name, tuple(sorted(kwargs.items())))
    if key not in _CACHE:
        if name not in _REGISTRY:
            raise ValueError(f"Unknown loss '{name}'. Choose from {list(_REGISTRY)}")
        _CACHE[key] = _REGISTRY[name](**kwargs)
    return _CACHE[key]
