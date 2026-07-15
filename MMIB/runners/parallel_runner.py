from multiprocessing import Pipe, Process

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
from MMIB.envs import make_env


def to_tensor(x):
    return torch.tensor(x, dtype=torch.float32, device=device)


def _store_float_tensor(x):
    return x.detach().to(dtype=torch.float16).cpu()


def _store_binary_tensor(x):
    return x.detach().to(dtype=torch.uint8).cpu()


def _store_comm_tensor(x):
    # Preserve weighted communication graphs in replay. Using uint8 here would
    # collapse any 0<weight<1 edge to zero and invalidate topology ablations.
    return x.detach().to(dtype=torch.float16).cpu()


def env_worker(remote, env_name, seed):
    env = make_env(env_name, seed=seed)
    if hasattr(env, "_debug_printed"):
        env._debug_printed = True

    def _current_comm_matrix():
        if hasattr(env, "get_metrics_comm_matrix"):
            return env.get_metrics_comm_matrix()
        return env.get_comm_matrix()

    def _current_state():
        if hasattr(env, "get_state"):
            return env.get_state()
        if hasattr(env, "env") and hasattr(env.env, "state"):
            return env.env.state()
        return None

    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                obs = env.reset(seed=data)
                remote.send(
                    {
                        "obs": obs,
                        "comm_matrix": _current_comm_matrix(),
                        "state": _current_state(),
                        "agents": list(env.agents),
                    }
                )
            elif cmd == "step":
                obs, rewards, dones, infos = env.step(data)
                remote.send(
                    {
                        "obs": obs,
                        "rewards": rewards,
                        "dones": dones,
                        "infos": infos,
                        "comm_matrix": _current_comm_matrix(),
                        "state": _current_state(),
                    }
                )
            elif cmd == "close":
                remote.close()
                break
            else:
                raise KeyError(f"Unknown worker command: {cmd}")
    finally:
        try:
            env.env.close()
        except Exception:
            pass


class ParallelEpisodeRunner:
    def __init__(self, env, controller, act_dim, algo, env_name=None, parallel_envs=4, seed=0):
        self.controller = controller
        self.act_dim = act_dim
        self.algo = algo
        self.env_name = env_name
        self.parallel_envs = max(1, parallel_envs)
        self.seed = seed
        self.t_env = 0
        self.agents = list(env.agents)

        self.parent_conns = []
        self.processes = []
        for env_idx in range(self.parallel_envs):
            parent_conn, worker_conn = Pipe()
            process = Process(target=env_worker, args=(worker_conn, self.env_name, self.seed + env_idx))
            process.daemon = True
            process.start()
            self.parent_conns.append(parent_conn)
            self.processes.append(process)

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
            "seen": False,
        }

    def _update_episode_metrics(self, tracker, infos, episode_steps):
        info = infos.get(self.agents[0], {}) if infos and self.agents else {}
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

    @staticmethod
    def _finalize_episode_metrics(tracker, episode_steps):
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

    def close(self):
        for conn in self.parent_conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for process in self.processes:
            process.join(timeout=1.0)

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

    def _build_transitions(self, obs, next_obs, rollout):
        transitions = []
        team_reward = float(np.mean(list(rollout["rewards"].values())))
        for i, agent_name in enumerate(self.agents):
            transitions.append(
                TransitionRecord(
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
            )
        return transitions

    def _annotate_returns(self, transitions):
        running = {agent_idx: 0.0 for agent_idx in range(num_agents)}
        for transition in reversed(transitions):
            if transition.done >= 1.0:
                running[transition.agent_id] = 0.0
            running[transition.agent_id] = float(transition.reward) + gamma * running[transition.agent_id]
            transition.return_to_go = running[transition.agent_id]

    def _policy_step(self, obs, comm_matrix, state, hidden_state, explore):
        action_mode = "multinomial" if explore else "greedy"
        return self._policy_step_with_mode(
            obs,
            comm_matrix,
            state,
            hidden_state,
            action_mode=action_mode,
            epsilon=0.0,
        )

    @staticmethod
    def _scheduled_epsilon(global_step):
        if train_epsilon_decay_steps <= 0:
            return train_epsilon_end
        progress = min(max(global_step, 0) / float(train_epsilon_decay_steps), 1.0)
        return train_epsilon_start + (train_epsilon_end - train_epsilon_start) * progress

    def _policy_step_with_mode(self, obs, comm_matrix, state, hidden_state, action_mode, epsilon):
        obs_all_tensor, h_list, h_all, next_hidden_state = self.controller.encode_obs_dict(
            obs,
            self.agents,
            hidden_state=hidden_state,
        )
        comm_tensor = torch.as_tensor(comm_matrix, dtype=torch.float32, device=self.controller.device)
        if state is None:
            state_tensor = obs_all_tensor.reshape(-1).to(dtype=torch.float32)
        else:
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.controller.device)
        msg_all, raw = self.controller.encode_messages(h_all, comm_tensor.unsqueeze(0), self.algo)
        if (
            not torch.isfinite(h_all).all()
            or not torch.isfinite(comm_tensor).all()
            or not torch.isfinite(raw).all()
            or not torch.isfinite(msg_all).all()
        ):
            raise RuntimeError(
                "Non-finite rollout tensor detected in parallel runner: "
                f"h_all={torch.isfinite(h_all).all().item()} "
                f"comm={torch.isfinite(comm_tensor).all().item()} "
                f"raw={torch.isfinite(raw).all().item()} "
                f"msg_all={torch.isfinite(msg_all).all().item()}"
            )
        msg_list = [msg_all[0, i, :] for i in range(num_agents)]
        raw_list = [raw[0, i, :] for i in range(num_agents)]
        msg_all_tensor = torch.stack(msg_list)
        obs_hidden_tensor = hidden_state
        if obs_hidden_tensor is None:
            obs_hidden_tensor = torch.zeros(1, num_agents, hidden_dim, device=self.controller.device)
        actions_dict, _, sampled_actions, _ = self.controller.sample_actions(
            h_list,
            msg_list,
            self.agents,
            explore=(action_mode in {"sample", "multinomial"}),
            action_mode=action_mode,
            epsilon=epsilon,
        )
        return {
            "raw": raw,
            "raw_list": raw_list,
            "msg_list": msg_list,
            "msg_all_tensor": msg_all_tensor,
            "obs_all_tensor": obs_all_tensor,
            "state_tensor": state_tensor,
            "obs_hidden_tensor": obs_hidden_tensor[0],
            "sampled_actions": sampled_actions,
            "comm_matrix": comm_tensor.float(),
            "actions_dict": actions_dict,
            "next_hidden_state": next_hidden_state,
        }

    def run(self, seed=None, replay_buffer=None, global_step=0, test_mode=False):
        base_seed = self.seed if seed is None else seed
        for env_idx, conn in enumerate(self.parent_conns):
            conn.send(("reset", base_seed + env_idx))

        states = [conn.recv() for conn in self.parent_conns]
        obs_batch = [state["obs"] for state in states]
        comm_batch = [state["comm_matrix"] for state in states]
        state_batch = [state["state"] for state in states]
        hidden_batch = [self.controller.init_hidden(batch_size=1) for _ in range(self.parallel_envs)]

        episode_rewards = [0.0 for _ in range(self.parallel_envs)]
        episode_steps = [0 for _ in range(self.parallel_envs)]
        finished = [False for _ in range(self.parallel_envs)]
        episode_records = [[] for _ in range(self.parallel_envs)]
        metric_trackers = [self._empty_episode_metrics() for _ in range(self.parallel_envs)]
        comm_stats = {}
        comm_stat_steps = 0

        while not all(finished):
            active_indices = [idx for idx, done in enumerate(finished) if not done]
            rollout_cache = {}
            if test_mode:
                action_mode = eval_action_mode
                epsilon = 0.0
            else:
                action_mode = train_action_mode
                epsilon = (
                    self._scheduled_epsilon(global_step + sum(episode_steps))
                    if action_mode in {"epsilon_greedy", "multinomial"}
                    else 0.0
                )

            for env_idx in active_indices:
                rollout = self._policy_step_with_mode(
                    obs_batch[env_idx],
                    comm_batch[env_idx],
                    state_batch[env_idx],
                    hidden_batch[env_idx],
                    action_mode=action_mode,
                    epsilon=epsilon,
                )
                rollout_cache[env_idx] = rollout
                step_comm_stats = self._comm_stats(rollout)
                for key, value in step_comm_stats.items():
                    comm_stats[key] = comm_stats.get(key, 0.0) + value
                comm_stat_steps += 1
                if env_idx == active_indices[0] and not test_mode and debug_rollout_logs:
                    current_step = global_step + sum(episode_steps)
                    if current_step % max(1, debug_rollout_interval) == 0:
                        self._debug_print(rollout, current_step)
                self.parent_conns[env_idx].send(("step", rollout["actions_dict"]))

            for env_idx in active_indices:
                result = self.parent_conns[env_idx].recv()
                rollout = rollout_cache[env_idx]
                next_obs = result["obs"]
                next_comm_matrix = result["comm_matrix"]
                next_state = result["state"]
                next_obs_all_tensor = self.controller.stack_obs_dict(next_obs, self.agents)
                next_comm_tensor = torch.as_tensor(next_comm_matrix, dtype=torch.float32, device=self.controller.device)
                if next_state is None:
                    next_state_tensor = next_obs_all_tensor.reshape(-1).to(dtype=torch.float32)
                else:
                    next_state_tensor = torch.as_tensor(next_state, dtype=torch.float32, device=self.controller.device)
                next_hidden_tensor = rollout["next_hidden_state"]
                if next_hidden_tensor is None:
                    next_hidden_tensor = torch.zeros(1, num_agents, hidden_dim, device=self.controller.device)
                elif not torch.isfinite(next_hidden_tensor).all():
                    raise RuntimeError("Non-finite next_hidden_state detected in parallel runner")
                rollout.update(
                    {
                        "rewards": result["rewards"],
                        "dones": result["dones"],
                        "next_obs_all_tensor": next_obs_all_tensor,
                        "next_state_tensor": next_state_tensor,
                        "next_obs_hidden_tensor": next_hidden_tensor[0],
                        "next_comm_matrix": next_comm_tensor.float(),
                    }
                )

                episode_records[env_idx].extend(self._build_transitions(obs_batch[env_idx], next_obs, rollout))

                obs_batch[env_idx] = next_obs
                comm_batch[env_idx] = next_comm_matrix
                state_batch[env_idx] = next_state
                hidden_batch[env_idx] = rollout["next_hidden_state"]
                episode_rewards[env_idx] += np.mean(list(result["rewards"].values()))
                episode_steps[env_idx] += 1
                self._update_episode_metrics(metric_trackers[env_idx], result.get("infos"), episode_steps[env_idx])
                finished[env_idx] = all(result["dones"].values()) or episode_steps[env_idx] >= max_cycles

        collected_episodes = []
        for env_idx in range(self.parallel_envs):
            if not episode_records[env_idx]:
                continue
            self._annotate_returns(episode_records[env_idx])
            collected_episodes.append(
                EpisodeRecord(
                    transitions=episode_records[env_idx],
                    episode_reward=episode_rewards[env_idx],
                    episode_steps=episode_steps[env_idx],
                )
            )

        episode_batch = build_episode_batch(collected_episodes) if collected_episodes else None
        if replay_buffer is not None and episode_batch is not None:
            if hasattr(replay_buffer, "insert_episode_batch"):
                replay_buffer.insert_episode_batch(episode_batch)
            else:
                for transition in episode_batch.flatten():
                    replay_buffer.push(transition)

        total_steps = sum(episode_steps)
        if not test_mode:
            self.t_env += total_steps
        if comm_stat_steps > 0:
            for key in list(comm_stats.keys()):
                comm_stats[key] /= comm_stat_steps
        finalized_metrics = [
            self._finalize_episode_metrics(metric_trackers[idx], episode_steps[idx])
            for idx in range(self.parallel_envs)
        ]
        finalized_metrics = [item for item in finalized_metrics if item]
        episode_metrics = {}
        if finalized_metrics:
            for key in finalized_metrics[0].keys():
                episode_metrics[key] = float(
                    np.mean([item[key] for item in finalized_metrics], dtype=np.float64)
                )
                comm_stats[f"task/{key}"] = episode_metrics[key]

        return {
            "episode_reward": float(np.mean(episode_rewards)),
            "episode_steps": int(np.mean(episode_steps)) if episode_steps else 0,
            "global_step_delta": total_steps,
            "episodes_collected": self.parallel_envs,
            "episode_batch": episode_batch,
            "stats": comm_stats,
            "episode_metrics": episode_metrics,
        }
