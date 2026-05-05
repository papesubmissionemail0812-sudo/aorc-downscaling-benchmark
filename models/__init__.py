from .unet import UNetModel
from .cgan import CGANModel
from .diffusion import DiffusionModel
from .corrdiff import CorrDiffModel

MODEL_REGISTRY = {
    "unet": UNetModel,
    "cgan": CGANModel,
    "diffusion": DiffusionModel,
    "corrdiff": CorrDiffModel,
}


def build_model(config: dict):
    name = config["model"]["name"]
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](config)
