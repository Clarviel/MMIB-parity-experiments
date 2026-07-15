import random
from typing import List, Dict, Any

import torch

from MMIB.components.episode_buffer import MMIBEpisodeBatch
from MMIB.components.transition_batch import EpisodeRecord, stack_transition_records


class ReplayBuffer:
    """
    Each transition is a dict with:
      obs, msg_aggr, action, reward, next_obs, next_msg_aggr, done, agent_id,
      obs_all, msg_all, next_obs_all, next_msg_all, act_all, comm_mat, new_comm_mat
    """

    def __init__(self, capacity: int, device: str):
        self.capacity = capacity
        self.device = device
        self.storage: List[Dict[str, Any]] = []
        self.idx = 0

    def __len__(self):
        return len(self.storage)

    def can_sample(self, batch_size: int) -> bool:
        return len(self.storage) >= batch_size

    def push(self, transition: Dict[str, Any]):
        if len(self.storage) < self.capacity:
            self.storage.append(None)
        self.storage[self.idx] = transition
        self.idx = (self.idx + 1) % self.capacity

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        if not self.can_sample(batch_size):
            raise ValueError(f"Cannot sample batch_size={batch_size} from replay buffer of size {len(self.storage)}")
        batch = random.sample(self.storage, batch_size)
        return stack_transition_records(batch, self.device)

    def uni_sample(self, batch_size: int):
        return self.sample(batch_size)

    def sample_latest(self, batch_size: int):
        if not self.can_sample(batch_size):
            raise ValueError(f"Cannot sample_latest batch_size={batch_size} from replay buffer of size {len(self.storage)}")
        if len(self.storage) < self.capacity and len(self.storage) == batch_size:
            return stack_transition_records(self.storage[-batch_size:], self.device)
        indices = [(self.idx - offset - 1) % len(self.storage) for offset in range(batch_size)]
        indices.reverse()
        batch = [self.storage[index] for index in indices]
        return stack_transition_records(batch, self.device)


class EpisodeReplayBuffer:
    def __init__(self, capacity: int, device: str):
        self.capacity = capacity
        self.device = device
        self.storage: List[EpisodeRecord] = []
        self.total_transitions = 0

    def __len__(self):
        return self.total_transitions

    @property
    def episodes_in_buffer(self) -> int:
        return len(self.storage)

    def can_sample(self, batch_size: int) -> bool:
        return self.total_transitions >= batch_size and self.episodes_in_buffer > 0

    def push_episode(self, episode: EpisodeRecord):
        episode_len = len(episode.transitions)
        if episode_len <= 0:
            return

        # Capacity is interpreted as a transition budget, not an episode budget.
        # Evict whole oldest episodes until the new episode fits.
        while self.storage and (self.total_transitions + episode_len > self.capacity):
            oldest = self.storage.pop(0)
            self.total_transitions -= len(oldest.transitions)

        # If a single episode is longer than the nominal budget, keep it alone.
        if (not self.storage) and episode_len > self.capacity:
            self.storage = [episode]
            self.total_transitions = episode_len
            return

        self.storage.append(episode)
        self.total_transitions += episode_len

    def insert_episode_batch(self, episode_batch: MMIBEpisodeBatch):
        for episode in episode_batch.episodes:
            self.push_episode(episode)

    def _sample_episode_records(self, num_episodes: int):
        if self.episodes_in_buffer == num_episodes:
            return list(self.storage)
        return random.sample(self.storage, num_episodes)

    def sample(self, batch_size: int):
        if not self.can_sample(batch_size):
            raise ValueError(
                f"Cannot sample batch_size={batch_size} from episode replay buffer with transitions={self.total_transitions}"
            )
        sampled_records = []
        sampled_transitions = []
        episode_order = list(range(self.episodes_in_buffer))
        random.shuffle(episode_order)
        for episode_idx in episode_order:
            record = self.storage[episode_idx]
            sampled_records.append(record)
            sampled_transitions.extend(record.flatten())
            if len(sampled_transitions) >= batch_size:
                break
        if len(sampled_transitions) > batch_size:
            sampled_transitions = random.sample(sampled_transitions, batch_size)
        return stack_transition_records(sampled_transitions, self.device)

    def sample_episode_batch(self, num_episodes: int) -> MMIBEpisodeBatch:
        if self.episodes_in_buffer == 0:
            raise ValueError("Cannot sample from empty episode replay buffer")
        num_episodes = min(num_episodes, self.episodes_in_buffer)
        return MMIBEpisodeBatch(self._sample_episode_records(num_episodes))

    def uni_sample(self, batch_size: int):
        return self.sample(batch_size)

    def sample_latest(self, batch_size: int):
        if not self.can_sample(batch_size):
            raise ValueError(
                f"Cannot sample_latest batch_size={batch_size} from episode replay buffer with transitions={self.total_transitions}"
            )
        sampled_transitions = []
        for episode in reversed(self.storage):
            sampled_transitions.extend(episode.flatten())
            if len(sampled_transitions) >= batch_size:
                break
        sampled_transitions = sampled_transitions[-batch_size:]
        return stack_transition_records(sampled_transitions, self.device)
