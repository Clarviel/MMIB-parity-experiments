from dataclasses import dataclass
from typing import Dict, Iterable, List, Union

import torch


@dataclass
class TransitionRecord:
    obs: torch.Tensor
    action: int
    reward: float
    done: float
    return_to_go: float
    agent_id: int
    state: torch.Tensor
    next_state: torch.Tensor
    obs_all: torch.Tensor
    obs_hidden_all: torch.Tensor
    next_obs_all: torch.Tensor
    next_obs_hidden_all: torch.Tensor
    comm_mat: torch.Tensor
    next_comm_mat: torch.Tensor
    act_all: torch.Tensor

    def as_dict(self) -> Dict[str, Union[torch.Tensor, int, float]]:
        return {
            "obs": self.obs,
            "action": self.action,
            "reward": self.reward,
            "done": self.done,
            "return_to_go": self.return_to_go,
            "agent_id": self.agent_id,
            "state": self.state,
            "next_state": self.next_state,
            "obs_all": self.obs_all,
            "obs_hidden_all": self.obs_hidden_all,
            "next_obs_all": self.next_obs_all,
            "next_obs_hidden_all": self.next_obs_hidden_all,
            "comm_mat": self.comm_mat,
            "next_comm_mat": self.next_comm_mat,
            "act_all": self.act_all,
        }


class TransitionBatch:
    def __init__(self, data: Dict[str, torch.Tensor]):
        self.data = data

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.data[key]

    def keys(self):
        return self.data.keys()

    def items(self):
        return self.data.items()

    def to_dict(self) -> Dict[str, torch.Tensor]:
        return dict(self.data)

    def __len__(self) -> int:
        return int(self.data["action"].shape[0]) if "action" in self.data else 0


@dataclass
class EpisodeRecord:
    transitions: List[TransitionRecord]
    episode_reward: float
    episode_steps: int

    def flatten(self) -> List[TransitionRecord]:
        return list(self.transitions)


def stack_transition_records(
    records: Iterable[Union[TransitionRecord, Dict[str, Union[torch.Tensor, int, float]]]],
    device: str,
) -> TransitionBatch:
    batch: List[Dict[str, Union[torch.Tensor, int, float]]] = []
    for record in records:
        batch.append(record.as_dict() if isinstance(record, TransitionRecord) else record)

    def stack(key, dtype=torch.float32):
        data = [item[key] for item in batch]
        return torch.stack(data).to(device, dtype=dtype)

    actions = torch.tensor([item["action"] for item in batch], device=device, dtype=torch.long)
    dones = torch.tensor([item["done"] for item in batch], device=device, dtype=torch.float32)
    rewards = torch.tensor([item["reward"] for item in batch], device=device, dtype=torch.float32)
    returns_to_go = torch.tensor([item["return_to_go"] for item in batch], device=device, dtype=torch.float32)
    agent_ids = torch.tensor([item["agent_id"] for item in batch], device=device, dtype=torch.long)

    return TransitionBatch(
        {
            "obs": stack("obs"),
            "action": actions,
            "reward": rewards,
            "return_to_go": returns_to_go,
            "done": dones,
            "agent_id": agent_ids,
            "state": stack("state"),
            "next_state": stack("next_state"),
            "obs_all": stack("obs_all"),
            "obs_hidden_all": stack("obs_hidden_all"),
            "next_obs_all": stack("next_obs_all"),
            "next_obs_hidden_all": stack("next_obs_hidden_all"),
            "act_all": stack("act_all"),
            "comm_mat": stack("comm_mat"),
            "next_comm_mat": stack("next_comm_mat"),
        }
    )
