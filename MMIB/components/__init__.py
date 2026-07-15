"""Shared MMIB components."""

from .episode_buffer import MMIBEpisodeBatch
from .replay_buffer import EpisodeReplayBuffer, ReplayBuffer


BUFFER_REGISTRY = {
    "replay_buffer": ReplayBuffer,
    "episode_replay_buffer": EpisodeReplayBuffer,
}


def make_buffer(name, *args, **kwargs):
    if name not in BUFFER_REGISTRY:
        raise KeyError(f"Unknown MMIB buffer: {name}")
    return BUFFER_REGISTRY[name](*args, **kwargs)


__all__ = ["ReplayBuffer", "EpisodeReplayBuffer", "MMIBEpisodeBatch", "BUFFER_REGISTRY", "make_buffer"]
