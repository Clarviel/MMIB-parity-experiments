import math

import torch
import torch.nn as nn
from MMIB.config import hidden_dim, msg_dim


class MINE(nn.Module):
    """
    Mutual Information Neural Estimation (MINE)
    DV (Donsker-Varadhan) lower bound:
        I(X;Y) >= E[T(x,y)] - log(E[exp(T(x,y_tilde))])
    We use a moving-average baseline for the exp term to reduce variance.
    """
    def __init__(self, input_dim: int = hidden_dim, ma_rate: float = 0.99):
        super().__init__()
        self.input_dim = int(input_dim)
        self.T = nn.Sequential(
            nn.Linear(self.input_dim + msg_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.ma_rate = ma_rate
        # moving-average of E[exp(T_neg)] for diagnostics / optional stabilization
        self.register_buffer("ma_et", torch.tensor(1.0))

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        # x: [B, input_dim], m: [B, msg_dim]
        return self.T(torch.cat([x, m], dim=-1))  # [B, 1]


def clamp_mi_for_log(mi_estimate: torch.Tensor) -> torch.Tensor:
    if not torch.isfinite(mi_estimate):
        return torch.tensor(float("nan"), device=mi_estimate.device, dtype=mi_estimate.dtype)
    return mi_estimate.clamp(min=-20.0, max=20.0)


def _mine_terms(mine: MINE, x: torch.Tensor, msg: torch.Tensor):
    assert x.dim() == 2, f"x must be [B, input_dim], got {x.shape}"
    assert msg.dim() == 2, f"msg must be [B, msg_dim], got {msg.shape}"
    assert x.shape[0] == msg.shape[0], f"batch mismatch: x {x.shape}, msg {msg.shape}"

    T_pos_raw = mine(x, msg).squeeze(-1)
    T_pos = T_pos_raw.mean()

    perm = torch.randperm(msg.size(0), device=msg.device)
    T_neg_raw = mine(x, msg[perm]).squeeze(-1)
    if not torch.isfinite(T_pos_raw).all() or not torch.isfinite(T_neg_raw).all():
        nan = torch.tensor(float("nan"), device=x.device, dtype=x.dtype)
        return nan, nan
    log_et = torch.logsumexp(T_neg_raw, dim=0) - math.log(max(1, msg.size(0)))
    return T_pos, log_et


def compute_mi(mine: MINE, x: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
    """
    Raw minibatch DV MI estimate used for downstream optimization.
    This does not update the EMA buffer and does not clamp the estimate.
    """
    T_pos, log_et = _mine_terms(mine, x, msg)
    mi_estimate = T_pos - log_et
    if not torch.isfinite(mi_estimate):
        return torch.tensor(float("nan"), device=x.device, dtype=x.dtype)
    return mi_estimate


def compute_mine_loss(mine: MINE, x: torch.Tensor, msg: torch.Tensor):
    """
    Standard DV MINE objective.

    Returns:
      mi_estimate: clamped minibatch DV estimate for diagnostics
      mine_loss: loss used to optimize the MINE network
    """
    T_pos, log_et = _mine_terms(mine, x, msg)
    raw_mi = T_pos - log_et
    if not torch.isfinite(raw_mi):
        nan = torch.tensor(float("nan"), device=x.device, dtype=x.dtype)
        return nan, nan
    et = torch.exp(log_et.clamp(min=-20.0, max=20.0)).clamp(min=1e-8, max=1e8)
    mi_estimate = clamp_mi_for_log(raw_mi)
    with torch.no_grad():
        mine.ma_et.mul_(mine.ma_rate).add_(et.detach() * (1.0 - mine.ma_rate))
    # Keep the EMA buffer for diagnostics, but optimize the standard
    # Donsker-Varadhan lower bound directly.
    mine_loss = -(raw_mi)
    return mi_estimate, mine_loss
