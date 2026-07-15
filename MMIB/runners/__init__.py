from .episode_runner import EpisodeRunner
from .parallel_runner import ParallelEpisodeRunner

REGISTRY = {
    "episode": EpisodeRunner,
    "parallel": ParallelEpisodeRunner,
}


def make_runner(name, *args, **kwargs):
    if name not in REGISTRY:
        raise KeyError(f"Unknown MMIB runner: {name}")
    return REGISTRY[name](*args, **kwargs)


__all__ = ["EpisodeRunner", "ParallelEpisodeRunner", "REGISTRY", "make_runner"]
