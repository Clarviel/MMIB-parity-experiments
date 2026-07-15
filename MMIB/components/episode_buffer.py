from dataclasses import dataclass
from typing import Iterable, List

from MMIB.components.transition_batch import EpisodeRecord, TransitionBatch, stack_transition_records


@dataclass
class MMIBEpisodeBatch:
    episodes: List[EpisodeRecord]

    @property
    def batch_size(self) -> int:
        return len(self.episodes)

    def flatten(self):
        transitions = []
        for episode in self.episodes:
            transitions.extend(episode.flatten())
        return transitions

    def sample_transitions(self, batch_size: int, device: str) -> TransitionBatch:
        transitions = self.flatten()
        if len(transitions) <= batch_size:
            return stack_transition_records(transitions, device)
        import random

        return stack_transition_records(random.sample(transitions, batch_size), device)


def build_episode_batch(episodes: Iterable[EpisodeRecord]) -> MMIBEpisodeBatch:
    return MMIBEpisodeBatch(list(episodes))
