import torch
import torch.nn as nn
from MMIB.config import comm_msg_temp, hidden_dim, msg_dim


class CommEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.temp = float(comm_msg_temp)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, msg_dim)
        )

    def forward(self, h):
        x = self.fc(h)
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=20.0, neginf=-20.0)
        x = torch.clamp(x, -20.0, 20.0)
        msg = torch.tanh(x / self.temp)
        if not torch.isfinite(msg).all():
            msg = torch.nan_to_num(msg, nan=0.0, posinf=1.0, neginf=-1.0)
        return msg
