import torch
import torch.nn as nn
from MMIB.config import critic_input_mode, hidden_dim, msg_dim, num_agents, use_mean_field


class Critic(nn.Module):
    """
    Local critic (kept for backward compatibility / ablations).
    """
    def __init__(self, action_dim):
        super().__init__()
        input_dim = hidden_dim + msg_dim + action_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, h, act_onehot, msg):
        x = torch.cat([h, act_onehot, msg], dim=-1)
        return self.net(x)


class CentralCritic(nn.Module):
    """
    Centralized CTDE critic.

    When a global state is available, use a paper-aligned centralized critic
    that consumes only the joint state and joint actions. If no explicit state
    is available, fall back to the earlier joint-latent approximation path.
    """
    def __init__(self, action_dim, state_dim=None, feature_dim=None, input_mode=None):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = int(action_dim)
        self.feature_dim = int(feature_dim or hidden_dim)
        self.input_mode = (input_mode or critic_input_mode).lower()
        if self.input_mode == "state" and not (state_dim is not None and state_dim > 0):
            self.input_mode = "joint_latent"
        self.use_state_input = self.input_mode == "state"
        self.use_mean_field_input = bool(use_mean_field)
        if self.input_mode == "state":
            input_dim = state_dim + num_agents * action_dim
        elif self.input_mode == "mean_field":
            if self.use_mean_field_input:
                input_dim = self.feature_dim + msg_dim + action_dim + action_dim
            else:
                input_dim = (
                    self.feature_dim
                    + num_agents * msg_dim
                    + action_dim
                    + num_agents * action_dim
                    + num_agents * num_agents
                )
        else:
            input_dim = num_agents * hidden_dim + num_agents * msg_dim + num_agents * action_dim + num_agents * num_agents
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h_all, msg_all, act_onehot, agent_id_oh, act_all=None, comm_mat=None, state=None):
        """
        h_all: [B, num_agents, hidden_dim] or None when using state input
        msg_all: [B, num_agents, msg_dim] or None when using state input
        act_onehot: [B, action_dim] (action of current agent)
        agent_id_oh: [B, num_agents] one-hot of agent index
        act_all: [B, num_agents, action_dim] (one-hot actions for all agents)
        comm_mat: [B, num_agents, num_agents] communication weights, sender -> receiver
        state: [B, state_dim] global state when available
        """
        B = state.shape[0] if state is not None else h_all.shape[0]
        if act_all is None:
            base_device = state.device if state is not None else h_all.device
            act_all = torch.zeros(B, num_agents, act_onehot.shape[-1], device=base_device)
        if comm_mat is None:
            base_device = state.device if state is not None else h_all.device
            comm_mat = torch.zeros(B, num_agents, num_agents, device=base_device)

        joint_act = act_all.reshape(B, -1)
        joint_comm = comm_mat.reshape(B, -1)
        if self.input_mode == "state":
            # Paper-faithful centralized critic: Q_omega(s_t, a_t)
            x = torch.cat([state, joint_act], dim=-1)
        elif self.input_mode == "mean_field":
            local_feat = (h_all * agent_id_oh.unsqueeze(-1)).sum(dim=1)
            if self.use_mean_field_input:
                local_msg = (msg_all * agent_id_oh.unsqueeze(-1)).sum(dim=1)
                receiver_weights = torch.bmm(comm_mat, agent_id_oh.unsqueeze(-1)).squeeze(-1)
                receiver_weights = receiver_weights * (1.0 - agent_id_oh)
                denom = receiver_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                mean_neighbor_act = (act_all * receiver_weights.unsqueeze(-1)).sum(dim=1) / denom
                x = torch.cat([local_feat, local_msg, act_onehot, mean_neighbor_act], dim=-1)
            else:
                x = torch.cat([local_feat, msg_all.reshape(B, -1), act_onehot, joint_act, joint_comm], dim=-1)
        else:
            joint_h = h_all.reshape(B, -1)
            joint_msg = msg_all.reshape(B, -1)
            x = torch.cat([joint_h, joint_msg, joint_act, joint_comm], dim=-1)
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=50.0, neginf=-50.0)
        x = torch.clamp(x, -50.0, 50.0)
        out = self.net(x)
        if not torch.isfinite(out).all():
            out = torch.nan_to_num(out, nan=0.0, posinf=50.0, neginf=-50.0)
        return out
