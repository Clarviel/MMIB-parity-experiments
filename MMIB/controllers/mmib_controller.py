import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from MMIB.components.communication import recompute_messages
from MMIB.config import (
    agent_type,
    actor_use_agent_id,
    channel_noise_std,
    comm_packet_drop_prob,
    commnet_full_graph,
    hidden_dim,
    msg_dim,
    num_agents,
    quantization_noise_std,
    stochastic_topology,
)
from MMIB.modules.actors import Actor
from MMIB.modules.encoders import CommEncoder, ObsEncoder, RNNObsEncoder


@dataclass
class AgentHandle:
    id: int
    obs_encoder: torch.nn.Module
    comm_encoder: torch.nn.Module
    actor: torch.nn.Module
    device: str

    def init_hidden(self, batch_size=1):
        if hasattr(self.obs_encoder, "init_hidden"):
            return self.obs_encoder.init_hidden(batch_size=batch_size, device=self.device)
        return None

    def encode_obs(self, obs, hidden_state=None):
        return self.obs_encoder(obs.to(self.device), hidden_state=hidden_state)

    def encode_msg(self, h):
        return self.comm_encoder(h.to(self.device))

    def act(self, h, msg, agent_id_oh=None):
        if agent_id_oh is not None:
            agent_id_oh = agent_id_oh.to(self.device)
        return self.actor(h.to(self.device), msg.to(self.device), agent_id_oh=agent_id_oh)


class MMIBController:
    def __init__(self, obs_dim, act_dim, device):
        self.device = device
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.agent_type = agent_type
        if self.agent_type == "rnn":
            self.shared_obs = RNNObsEncoder(obs_dim).to(device)
        elif self.agent_type == "mlp":
            self.shared_obs = ObsEncoder(obs_dim).to(device)
        else:
            raise ValueError(f"Unsupported AGENT_TYPE: {self.agent_type}")
        self.shared_comm = CommEncoder().to(device)
        self.shared_actor = Actor(act_dim).to(device)
        self.agents = [
            AgentHandle(i, self.shared_obs, self.shared_comm, self.shared_actor, device)
            for i in range(num_agents)
        ]
        self.target_agents = copy.deepcopy(self.agents)
        self._set_target_eval()

    def checkpoint_state(self):
        return {
            "shared_obs": self.shared_obs.state_dict(),
            "shared_comm": self.shared_comm.state_dict(),
            "shared_actor": self.shared_actor.state_dict(),
            "target_shared_obs": self.target_agents[0].obs_encoder.state_dict(),
            "target_shared_comm": self.target_agents[0].comm_encoder.state_dict(),
            "target_shared_actor": self.target_agents[0].actor.state_dict(),
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "agent_type": self.agent_type,
        }

    def load_checkpoint_state(self, state):
        ckpt_agent_type = state.get("agent_type", "mlp")
        if ckpt_agent_type != self.agent_type:
            raise ValueError(
                f"Checkpoint agent_type mismatch: checkpoint={ckpt_agent_type}, current={self.agent_type}. "
                "Please load with a matching --agent-type or config setting."
            )
        if "shared_obs" in state:
            self.shared_obs.load_state_dict(state["shared_obs"])
            self.shared_comm.load_state_dict(state["shared_comm"])
            self.shared_actor.load_state_dict(state["shared_actor"])
        elif "agents" in state:
            first_agent = state["agents"][0]
            self.shared_obs.load_state_dict(first_agent["obs_encoder"])
            self.shared_comm.load_state_dict(first_agent["comm_encoder"])
            self.shared_actor.load_state_dict(first_agent["actor"])
        else:
            raise KeyError("Checkpoint is missing controller state")

        target_obs_state = state.get("target_shared_obs", self.shared_obs.state_dict())
        target_comm_state = state.get("target_shared_comm", self.shared_comm.state_dict())
        target_actor_state = state.get("target_shared_actor", self.shared_actor.state_dict())
        for target_agent in self.target_agents:
            target_agent.obs_encoder.load_state_dict(target_obs_state)
            target_agent.comm_encoder.load_state_dict(target_comm_state)
            target_agent.actor.load_state_dict(target_actor_state)
        self._set_target_eval()

    def _set_target_eval(self):
        for agent in self.target_agents:
            agent.obs_encoder.eval()
            agent.comm_encoder.eval()
            agent.actor.eval()

    def move_to_device(self):
        for agent in self.agents + self.target_agents:
            agent.obs_encoder.to(self.device)
            agent.comm_encoder.to(self.device)
            agent.actor.to(self.device)

    def build_comm_matrix(self, env, algo):
        if algo == "indep":
            return torch.zeros(num_agents, num_agents, device=self.device)
        if algo == "commnet":
            if commnet_full_graph:
                return torch.ones(num_agents, num_agents, device=self.device) - torch.eye(num_agents, device=self.device)
            if hasattr(env, "get_metrics_comm_matrix"):
                return torch.as_tensor(
                    env.get_metrics_comm_matrix(),
                    dtype=torch.float32,
                    device=self.device,
                )
            return torch.tensor(
                env.get_comm_matrix(stochastic=stochastic_topology),
                dtype=torch.float32,
                device=self.device,
            )
        if hasattr(env, "get_metrics_comm_matrix"):
            return torch.as_tensor(
                env.get_metrics_comm_matrix(),
                dtype=torch.float32,
                device=self.device,
            )
        return torch.tensor(
            env.get_comm_matrix(stochastic=stochastic_topology),
            dtype=torch.float32,
            device=self.device,
        )

    def encode_messages(self, h_all, comm_mat, algo, target=False):
        agents = self.target_agents if target else self.agents
        return recompute_messages(
            h_all=h_all,
            agents=agents,
            comm_mat=comm_mat,
            quant_std=quantization_noise_std,
            chan_std=channel_noise_std,
            drop_prob=comm_packet_drop_prob,
            algo=algo,
        )

    def init_hidden(self, batch_size=1, target=False):
        agents = self.target_agents if target else self.agents
        base_hidden = agents[0].init_hidden(batch_size=batch_size)
        if base_hidden is None:
            return None
        return base_hidden.unsqueeze(1).expand(batch_size, num_agents, hidden_dim).contiguous()

    def stack_obs_dict(self, obs_dict, agent_names):
        obs_tensors = []
        for idx, agent_name in enumerate(agent_names):
            obs_tensor = torch.as_tensor(obs_dict[agent_name], dtype=torch.float32, device=self.device)
            obs_tensors.append(obs_tensor)
        return torch.stack(obs_tensors)

    def encode_obs_batch(self, obs_all, hidden_state=None, target=False):
        agents = self.target_agents if target else self.agents
        if obs_all.dim() == 2:
            obs_all = obs_all.unsqueeze(0)
        if not torch.isfinite(obs_all).all():
            obs_all = torch.nan_to_num(obs_all, nan=0.0, posinf=50.0, neginf=-50.0)
        obs_all = torch.clamp(obs_all, -50.0, 50.0)
        batch_size = obs_all.shape[0]
        obs_flat = obs_all.reshape(batch_size * num_agents, -1)
        hidden_flat = None
        if hidden_state is not None:
            hidden_flat = hidden_state.reshape(batch_size * num_agents, -1)
        h_flat = agents[0].encode_obs(obs_flat, hidden_state=hidden_flat)
        if not torch.isfinite(h_flat).all():
            h_flat = torch.nan_to_num(h_flat, nan=0.0, posinf=50.0, neginf=-50.0)
        h_flat = torch.clamp(h_flat, -50.0, 50.0)
        h_all = h_flat.reshape(batch_size, num_agents, -1)
        if not torch.isfinite(h_all).all():
            h_all = torch.nan_to_num(h_all, nan=0.0, posinf=50.0, neginf=-50.0)
        h_all = torch.clamp(h_all, -50.0, 50.0)
        next_hidden = None
        if hidden_state is not None or self.agent_type == "rnn":
            next_hidden = h_all
            if not torch.isfinite(next_hidden).all():
                next_hidden = torch.nan_to_num(next_hidden, nan=0.0, posinf=50.0, neginf=-50.0)
            next_hidden = torch.clamp(next_hidden, -50.0, 50.0)
        return h_all, next_hidden

    def encode_obs_dict(self, obs_dict, agent_names, hidden_state=None, target=False):
        obs_all = self.stack_obs_dict(obs_dict, agent_names)
        h_all, next_hidden = self.encode_obs_batch(obs_all, hidden_state=hidden_state, target=target)
        h_list = [h_all[0, i, :] for i in range(num_agents)]
        return obs_all, h_list, h_all, next_hidden

    def action_dist_all(self, h_all, msg_all, target=False):
        agents = self.target_agents if target else self.agents
        if h_all.dim() == 2:
            h_all = h_all.unsqueeze(0)
        if msg_all.dim() == 2:
            msg_all = msg_all.unsqueeze(0)
        batch_size = h_all.shape[0]
        h_flat = h_all.reshape(batch_size * num_agents, -1)
        msg_flat = msg_all.reshape(batch_size * num_agents, -1)
        agent_id_oh = None
        if actor_use_agent_id:
            agent_ids = torch.arange(num_agents, device=self.device).unsqueeze(0).expand(batch_size, num_agents)
            agent_id_oh = F.one_hot(agent_ids.reshape(-1), num_classes=num_agents).float()
        return agents[0].act(h_flat, msg_flat, agent_id_oh=agent_id_oh)

    def sample_actions(self, h_list, msg_list, agent_names, explore=True, target=False, action_mode="sample", epsilon=0.0):
        actions_dict = {}
        h_all = torch.stack(h_list, dim=0).unsqueeze(0)
        msg_all = torch.stack(msg_list, dim=0).unsqueeze(0)
        dist = self.action_dist_all(h_all, msg_all, target=target)
        probs = dist.probs.reshape(num_agents, self.act_dim)
        if action_mode == "sample":
            actions = dist.sample() if explore else torch.argmax(probs, dim=-1)
        elif action_mode == "multinomial":
            if explore:
                sample_probs = probs
                if epsilon > 0.0:
                    uniform = torch.ones_like(sample_probs) / float(self.act_dim)
                    sample_probs = (1.0 - epsilon) * sample_probs + epsilon * uniform
                    sample_probs = sample_probs / sample_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                actions = Categorical(probs=sample_probs).sample()
            else:
                actions = torch.argmax(probs, dim=-1)
        elif action_mode == "greedy":
            actions = torch.argmax(probs, dim=-1)
        elif action_mode == "epsilon_greedy":
            actions = torch.argmax(probs, dim=-1)
            if epsilon > 0.0:
                random_mask = torch.rand(num_agents, device=probs.device) < epsilon
                random_actions = torch.randint(self.act_dim, size=actions.shape, device=probs.device)
                actions = torch.where(random_mask, random_actions, actions)
        else:
            raise ValueError(f"Unknown action_mode: {action_mode}")

        dists = [Categorical(probs=probs[idx]) for idx in range(num_agents)]
        sampled_actions = [actions[idx] for idx in range(num_agents)]
        act_all_tensor = torch.nn.functional.one_hot(actions, self.act_dim).float()
        for idx, agent_name in enumerate(agent_names):
            actions_dict[agent_name] = int(actions[idx].item())
        return actions_dict, dists, sampled_actions, act_all_tensor

    def soft_update_targets(self, tau):
        with torch.no_grad():
            target_agent = self.target_agents[0]
            agent = self.agents[0]
            for target_module, module in (
                (target_agent.actor, agent.actor),
                (target_agent.obs_encoder, agent.obs_encoder),
                (target_agent.comm_encoder, agent.comm_encoder),
            ):
                for target_param, param in zip(target_module.parameters(), module.parameters()):
                    target_param.data.mul_(1 - tau).add_(param.data * tau)
        self._set_target_eval()
