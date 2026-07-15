from .mmib_learner import MMIBLearner

REGISTRY = {
    "mmib_learner": MMIBLearner,
}


def make_learner(name, *args, **kwargs):
    if name not in REGISTRY:
        raise KeyError(f"Unknown MMIB learner: {name}")
    return REGISTRY[name](*args, **kwargs)


__all__ = ["MMIBLearner", "REGISTRY", "make_learner"]
