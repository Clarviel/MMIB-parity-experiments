def train_run(*args, **kwargs):
    from .train import run

    return run(*args, **kwargs)


def evaluate_run(*args, **kwargs):
    from .evaluate import run

    return run(*args, **kwargs)


def launch_main(*args, **kwargs):
    from .launch import main

    return main(*args, **kwargs)


REGISTRY = {
    "train": train_run,
    "evaluate": evaluate_run,
    "launch": launch_main,
}

__all__ = ["REGISTRY", "train_run", "evaluate_run", "launch_main"]
