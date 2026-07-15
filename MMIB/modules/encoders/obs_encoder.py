import torch
import torch.nn as nn
import torch.nn.functional as F
from MMIB.config import hidden_dim


class ObsEncoder(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def init_hidden(self, batch_size=None, device=None):
        return None

    def forward(self, obs, hidden_state=None):
        x = self.net(obs)
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=50.0, neginf=-50.0)
        return torch.clamp(x, -50.0, 50.0)


class RNNObsEncoder(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.rnn = nn.GRUCell(hidden_dim, hidden_dim)

    def init_hidden(self, batch_size=None, device=None):
        if batch_size is None:
            batch_size = 1
        weight = self.fc1.weight
        hidden = weight.new_zeros(batch_size, hidden_dim)
        if device is not None:
            hidden = hidden.to(device)
        return hidden

    def forward(self, obs, hidden_state=None):
        x = F.relu(self.fc1(obs), inplace=True)
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=50.0, neginf=-50.0)
        x = torch.clamp(x, -50.0, 50.0)
        if hidden_state is None:
            hidden_state = self.init_hidden(batch_size=x.shape[0], device=x.device)
        else:
            hidden_state = hidden_state.reshape(x.shape[0], hidden_dim).to(x.device)
            if not torch.isfinite(hidden_state).all():
                hidden_state = torch.nan_to_num(hidden_state, nan=0.0, posinf=50.0, neginf=-50.0)
            hidden_state = torch.clamp(hidden_state, -50.0, 50.0)
        out = self.rnn(x, hidden_state)
        if not torch.isfinite(out).all():
            out = torch.nan_to_num(out, nan=0.0, posinf=50.0, neginf=-50.0)
        return torch.clamp(out, -50.0, 50.0)
