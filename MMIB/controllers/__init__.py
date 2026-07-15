from .mmib_controller import MMIBController

REGISTRY = {
    "mmib_controller": MMIBController,
}


def make_controller(name, *args, **kwargs):
    if name not in REGISTRY:
        raise KeyError(f"Unknown MMIB controller: {name}")
    return REGISTRY[name](*args, **kwargs)


__all__ = ["MMIBController", "REGISTRY", "make_controller"]
