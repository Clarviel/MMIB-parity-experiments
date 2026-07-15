import numpy as np
import torch

from MMIB.components.episode_buffer import build_episode_batch
from MMIB.components.transition_batch import EpisodeRecord, TransitionRecord
from MMIB.components.utils.misc import one_hot
from MMIB.config import (
    debug_rollout_interval,
    debug_rollout_logs,
    device,
    eval_action_mode,
    gamma,
    hidden_dim,
    max_cycles,
    num_agents,
    train_action_mode,
    train_epsilon_decay_steps,
    train_epsilon_end,
    train_epsilon_start,
)


def to_tensor(x):
    return torch.tensor(x, dtype=torch.float32, device=device)


def _store_float_tensor(x):
    return x.detach().to(dtype=torch.float16).cpu()


def _store_binary_tensor(x):
    return x.detach().to(dtype=torch.uint8).cpu()


def _store_comm_tensor(x):
    # Communication matrices may be weighted in ablations (for example when
    # stochastic_topology=False). Keep them as floating point so replay does
    # not silently destroy edge weights.
    return x.detach().to(dtype=torch.float16).cpu()


class EpisodeRunner:
    def __init__(self, env, controller, act_dim, algo):
        self.env = env
        self.controller = controller
        self.act_dim = act_dim
        self.algo = algo
        self.t_env = 0

    def _comm_stats(self, rollout):
        comm = rollout["comm_matrix"]
        off_diag = comm * (1 - torch.eye(num_agents, device=comm.device))
        active_links = (off_diag > 1e-8).float()
        receiver_mass = off_diag.sum(dim=0)
        receiver_coverage = (receiver_mass > 1e-8).float().mean().item()
        return {
            "comm/active_link_ratio": active_links.mean().item(),
            "comm/receiver_coverage": receiver_coverage,
            "comm/weight_mean": off_diag.mean().item(),
            "comm/msg_abs_mean": rollout["msg_all_tensor"].abs().mean().item(),
            "comm/raw_abs_mean": rollout["raw"].abs().mean().item(),
        }

    @staticmethod
    def _empty_episode_metrics():
        return {
            "success_rate": 0.0,
            "time_to_goal": float(max_cycles),
            "formation_error": 0.0,
            "collision_rate": 0.0,
            "connectivity_ratio": 0.0,
            "zero_receivers": 0.0,
        }

    def _update_episode_metrics(self, tracker, infos, episode_steps):
        info = infos.get(self.env.agents[0], {}) if infos and self.env.agents else {}
        if not info:
            return
        tracked_keys = (
            "success",
            "formation_error",
            "collision_count",
            "connectivity_ratio",
            "zero_receivers",
        )
        if not any(key in info for key in tracked_keys):
            return

        tracker["seen"] = True
        tracker["formation_error"] += float(info.get("formation_error", 0.0))
        tracker["connectivity_ratio"] += float(info.get("connectivity_ratio", 0.0))
        tracker["zero_receivers"] += float(info.get("zero_receivers", 0.0))
        if float(info.get("collision_count", 0.0)) > 0.0:
            tracker["collision_rate"] += 1.0
        if tracker["success_rate"] < 0.5 and bool(info.get("success", False)):
            tracker["success_rate"] = 1.0
            tracker["time_to_goal"] = float(episode_steps)

    def _finalize_episode_metrics(self, tracker, episode_steps):
        if not tracker["seen"] or episode_steps <= 0:
            return {}
        return {
            "success_rate": float(tracker["success_rate"]),
            "time_to_goal": float(tracker["time_to_goal"]),
            "formation_error": float(tracker["formation_error"] / episode_steps),
            "collision_rate": float(tracker["collision_rate"] / episode_steps),
            "connectivity_ratio": float(tracker["connectivity_ratio"] / episode_steps),
            "zero_receivers": float(tracker["zero_receivers"] / episode_steps),
        }

    def _build_transitions(self, obs, next_obs, rollout):
        transitions = []
        team_reward = float(np.mean(list(rollout["rewards"].values())))
        for i, agent_name in enumerate(self.env.agents):
            transition = TransitionRecord(
                obs=_store_float_tensor(to_tensor(obs[agent_name])),
                action=rollout["sampled_actions"][i].item(),
                reward=team_reward,
                done=float(rollout["dones"].get(agent_name, False)),
                return_to_go=0.0,
                agent_id=i,
                state=_store_float_tensor(rollout["state_tensor"]),
                next_state=_store_float_tensor(rollout["next_state_tensor"]),
                obs_all=_store_float_tensor(rollout["obs_all_tensor"]),
                obs_hidden_all=_store_float_tensor(rollout["obs_hidden_tensor"]),
                next_obs_all=_store_float_tensor(rollout["next_obs_all_tensor"]),
                next_obs_hidden_all=_store_float_tensor(rollout["next_obs_hidden_tensor"]),
                comm_mat=_store_comm_tensor(rollout["comm_matrix"]),
                next_comm_mat=_store_comm_tensor(rollout["next_comm_matrix"]),
                act_all=_store_binary_tensor(torch.stack([one_hot(a, self.act_dim) for a in rollout["sampled_actions"]])),
            )
            transitions.append(transition)
        return transitions

    def _annotate_returns(self, transitions):
        running = {agent_idx: 0.0 for agent_idx in range(num_agents)}
        for transition in reversed(transitions):
            if transition.done >= 1.0:
                running[transition.agent_id] = 0.0
            running[transition.agent_id] = float(transition.reward) + gamma * running[transition.agent_id]
            transition.return_to_go = running[transition.agent_id]

    def _debug_print(self, rollout, global_step):
        with torch.no_grad():
            comm_dbg = rollout["comm_matrix"].unsqueeze(0)
            num_a = comm_dbg.shape[1]
            diag_mask = (1 - torch.eye(num_a, device=comm_dbg.device)).unsqueeze(0)
            comm_off = comm_dbg * diag_mask
            denom = comm_off.sum(dim=1)
            zero_receivers = (denom.squeeze(0) <= 1e-8).sum().item()
            sat = (rollout["raw"].abs() > 0.95).float().mean().item()
            receiver_coverage = (denom.squeeze(0) > 1e-8).float().mean().item()
            print(
                f"[DBG step={global_step}] "
                f"raw_abs_mean={rollout['raw'].abs().mean().item():.4f} "
                f"msg_abs_mean={rollout['msg_all_tensor'].abs().mean().item():.4f} "
                f"raw_sat={sat:.3f} "
                f"link_ratio={(comm_off > 1e-8).float().mean().item():.3f} "
                f"recv_cov={receiver_coverage:.3f} "
                f"zero_recv={zero_receivers}/{num_a}"
            )

    @staticmethod
    def _scheduled_epsilon(global_step):
        if train_epsilon_decay_steps <= 0:
            return train_epsilon_end
        progress = min(max(global_step, 0) / float(train_epsilon_decay_steps), 1.0)
        return train_epsilon_start + (train_epsilon_end - train_epsilon_start) * progress

    def _action_selection(self, test_mode, global_step, action_mode_override=None):
        if action_mode_override is not None:
            action_mode = action_mode_override
        else:
            action_mode = eval_action_mode if test_mode else train_action_mode
        epsilon = (
            self._scheduled_epsilon(global_step)
            if (not test_mode and action_mode in {"epsilon_greedy", "multinomial"})
            else 0.0
        )
        return action_mode, epsilon

    def rollout_step(self, obs, hidden_state, action_mode="sample", epsilon=0.0):
        obs_all_tensor, h_list, h_all, next_hidden_state = self.controller.encode_obs_dict(
            obs,
            self.env.agents,
            hidden_state=hidden_state,
        )
        comm_matrix = self.controller.build_comm_matrix(self.env, self.algo)
        if hasattr(self.env, "get_state"):
            state_tensor = torch.as_tensor(self.env.get_state(), dtype=torch.float32, device=self.controller.device)
        else:
            state_tensor = obs_all_tensor.reshape(-1).to(dtype=torch.float32)
        msg_all, raw = self.controller.encode_messages(h_all, comm_matrix.unsqueeze(0), self.algo)
        if (
            not torch.isfinite(h_all).all()
            or not torch.isfinite(comm_matrix).all()
            or not torch.isfinite(raw).all()
            or not torch.isfinite(msg_all).all()
        ):
            raise RuntimeError(
                "Non-finite rollout tensor detected in episode runner: "
                f"h_all={torch.isfinite(h_all).all().item()} "
                f"comm={torch.isfinite(comm_matrix).all().item()} "
                f"raw={torch.isfinite(raw).all().item()} "
                f"msg_all={torch.isfinite(msg_all).all().item()}"
            )
        msg_list = [msg_all[0, i, :] for i in range(num_agents)]
        raw_list = [raw[0, i, :] for i in range(num_agents)]
        msg_all_tensor = torch.stack(msg_list)

        actions_dict, _, sampled_actions, _ = self.controller.sample_actions(
            h_list,
            msg_list,
            self.env.agents,
            explore=(action_mode in {"sample", "multinomial"}),
            action_mode=action_mode,
            epsilon=epsilon,
        )
        next_obs, rewards, dones, infos = self.env.step(actions_dict)
        next_obs_all_tensor = self.controller.stack_obs_dict(next_obs, self.env.agents)
        next_comm_matrix = self.controller.build_comm_matrix(self.env, self.algo)
        if hasattr(self.env, "get_state"):
            next_state_tensor = torch.as_tensor(self.env.get_state(), dtype=torch.float32, device=self.controller.device)
        else:
            next_state_tensor = next_obs_all_tensor.reshape(-1).to(dtype=torch.float32)
        obs_hidden_tensor = hidden_state
        if obs_hidden_tensor is None:
            obs_hidden_tensor = torch.zeros(1, num_agents, hidden_dim, device=self.controller.device)
        next_hidden_tensor = next_hidden_state
        if next_hidden_tensor is None:
            next_hidden_tensor = torch.zeros(1, num_agents, hidden_dim, device=self.controller.device)
        elif not torch.isfinite(next_hidden_tensor).all():
            raise RuntimeError("Non-finite next_hidden_state detected in episode runner")
        return {
            "raw": raw,
            "raw_list": raw_list,
            "msg_list": msg_list,
            "msg_all_tensor": msg_all_tensor,
            "obs_all_tensor": obs_all_tensor,
            "state_tensor": state_tensor,
            "obs_hidden_tensor": obs_hidden_tensor[0],
            "sampled_actions": sampled_actions,
            "next_obs": next_obs,
            "rewards": rewards,
            "dones": dones,
            "next_obs_all_tensor": next_obs_all_tensor,
            "next_state_tensor": next_state_tensor,
            "next_obs_hidden_tensor": next_hidden_tensor[0],
            "comm_matrix": comm_matrix.float(),
            "next_comm_matrix": next_comm_matrix.float(),
            "infos": infos,
            "next_hidden_state": next_hidden_state,
        }

    def run(
        self,
        seed=None,
        replay_buffer=None,
        global_step=0,
        test_mode=False,
        explore_override=None,
        log_debug=None,
        action_mode_override=None,
    ):
        obs = self.env.reset(seed=seed)
        hidden_state = self.controller.init_hidden(batch_size=1)
        episode_reward = 0.0
        episode_steps = 0
        episode_transitions = []
        comm_stats = {}
        metric_tracker = {
            **self._empty_episode_metrics(),
            "seen": False,
        }
        if action_mode_override is None and explore_override is not None:
            action_mode_override = "sample" if explore_override else "greedy"
        action_mode, epsilon = self._action_selection(test_mode, global_step, action_mode_override=action_mode_override)
        if log_debug is None:
            log_debug = debug_rollout_logs and (not test_mode)

        for _ in range(max_cycles):
            rollout = self.rollout_step(obs, hidden_state, action_mode=action_mode, epsilon=epsilon)
            current_step = global_step + episode_steps
            step_comm_stats = self._comm_stats(rollout)
            for key, value in step_comm_stats.items():
                comm_stats[key] = comm_stats.get(key, 0.0) + value

            if current_step % max(1, debug_rollout_interval) == 0 and log_debug:
                self._debug_print(rollout, current_step)

            episode_transitions.extend(self._build_transitions(obs, rollout["next_obs"], rollout))

            obs = rollout["next_obs"]
            hidden_state = rollout["next_hidden_state"]
            episode_reward += np.mean(list(rollout["rewards"].values()))
            episode_steps += 1
            self._update_episode_metrics(metric_tracker, rollout.get("infos"), episode_steps)
            if all(rollout["dones"].values()):
                break

        if not test_mode:
            self.t_env += episode_steps

        episode_batch = None
        if episode_transitions:
            self._annotate_returns(episode_transitions)
            episode_batch = build_episode_batch(
                [
                    EpisodeRecord(
                        transitions=episode_transitions,
                        episode_reward=episode_reward,
                        episode_steps=episode_steps,
                    )
                ]
            )
        if replay_buffer is not None and episode_batch is not None:
            if hasattr(replay_buffer, "insert_episode_batch"):
                replay_buffer.insert_episode_batch(episode_batch)
            else:
                for transition in episode_batch.flatten():
                    replay_buffer.push(transition)
        if episode_steps > 0:
            for key in list(comm_stats.keys()):
                comm_stats[key] /= episode_steps
        episode_metrics = self._finalize_episode_metrics(metric_tracker, episode_steps)
        for key, value in episode_metrics.items():
            comm_stats[f"task/{key}"] = value

        return {
            "episode_reward": episode_reward,
            "episode_steps": episode_steps,
            "global_step_delta": episode_steps,
            "episodes_collected": 1,
            "episode_batch": episode_batch,
            "stats": comm_stats,
            "episode_metrics": episode_metrics,
        }
