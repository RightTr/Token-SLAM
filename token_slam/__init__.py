"""Token-SLAM persistent map and S4-compatible continuous solver."""
from .config import Config, load_config

__all__ = ["Config", "load_config", "Keyframe", "TokenMap", "TokenSolver", "TokenSLAM"]


def __getattr__(name):
    if name in {"Keyframe", "TokenMap"}:
        from . import map as module
    elif name == "TokenSolver":
        from . import solver as module
    elif name == "TokenSLAM":
        from . import system as module
    else:
        raise AttributeError(name)
    return getattr(module, name)
