import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from MMIB.config import actor_use_agent_id, hidden_dim, msg_dim, num_agents

class Actor(nn.Module):
    def __init__(self, action_dim):
        super().__init__()
        input_dim = hidden_dim + msg_dim + (num_agents if actor_use_agent_id else 0)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, h, msg, agent_id_oh=None):
        inputs = [h, msg]
        if actor_use_agent_id:
            if agent_id_oh is None:
                raise ValueError("agent_id_oh must be provided when actor_use_agent_id is enabled")
            inputs.append(agent_id_oh)
        x = torch.cat(inputs, dim=-1)
        logits = self.net(x)
        if not torch.isfinite(logits).all():
            logits = torch.nan_to_num(logits, nan=0.0, posinf=50.0, neginf=-50.0)
        logits = torch.clamp(logits, -50.0, 50.0)
        return Categorical(logits=logits)
