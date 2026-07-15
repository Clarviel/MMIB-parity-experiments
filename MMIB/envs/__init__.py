from .quadruped_mujoco import QuadrupedMujocoWrapper
from .simple_spread import SimpleSpreadWrapper


REGISTRY = {
    "simple_spread": SimpleSpreadWrapper,
    "quadruped_mujoco": QuadrupedMujocoWrapper,
}


def make_env(name, **kwargs):
    if name not in REGISTRY:
        raise KeyError(f"Unknown MMIB env: {name}")
    return REGISTRY[name](**kwargs)


__all__ = [
    "QuadrupedMujocoWrapper",
    "SimpleSpreadWrapper",
    "REGISTRY",
    "make_env",
]
