import numpy as np
try:
    from mpe2 import simple_spread_v3
except ModuleNotFoundError:
    from pettingzoo.mpe import simple_spread_v3
from MMIB.config import (
    comm_decay_alpha,
    comm_link_model,
    comm_radius,
    debug_env_logs,
    max_cycles,
    num_agents,
    obs_crop_message,
    partial_visible_landmarks,
    simple_spread_obs_mode,
    simple_spread_collision_coef,
    simple_spread_reward_mode,
    simple_spread_reward_scale,
    stochastic_topology,
)


class SimpleSpreadWrapper:
    def __init__(self, seed=None):
        self.env = simple_spread_v3.parallel_env(
            N=num_agents, local_ratio=0.5, max_cycles=max_cycles, continuous_actions=False
        )
        for agent in self.env.unwrapped.world.agents:
            agent.size = 0.05
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        # `agents` is only populated after reset on the parallel wrapper, so rely on possible_agents.
        self.agents = list(self.env.possible_agents)
        self.positions = np.zeros((num_agents, 2), dtype=np.float32)
        self._debug_printed = False

    def _shared_team_reward(self):
        world = self.env.unwrapped.world
        scenario = self.env.unwrapped.scenario
        global_reward = float(scenario.global_reward(world))
        collision_terms = np.zeros(len(world.agents), dtype=np.float32)
        for i, agent_i in enumerate(world.agents):
            for j in range(i + 1, len(world.agents)):
                agent_j = world.agents[j]
                if scenario.is_collision(agent_i, agent_j):
                    collision_terms[i] -= float(simple_spread_collision_coef)
                    collision_terms[j] -= float(simple_spread_collision_coef)
        per_agent_reward = global_reward + collision_terms
        team_reward = float(np.mean(per_agent_reward) * float(simple_spread_reward_scale))
        collision_pairs = float((-collision_terms.sum() / max(float(simple_spread_collision_coef), 1e-8)) / 2.0)
        return team_reward, global_reward, collision_pairs, collision_terms, per_agent_reward

    def _paper_rewards(self):
        """Paper-style Simple-Spread reward used by the simplified version."""
        world = self.env.unwrapped.world
        agent_positions = np.stack(
            [np.asarray(agent.state.p_pos, dtype=np.float32) for agent in world.agents],
            axis=0,
        )
        landmark_positions = np.stack(
            [np.asarray(landmark.state.p_pos, dtype=np.float32) for landmark in world.landmarks],
            axis=0,
        )

        deltas = landmark_positions[:, None, :] - agent_positions[None, :, :]
        min_distances = np.linalg.norm(deltas, axis=-1).min(axis=1)
        landmark_reward = -float(min_distances.sum())

        collision_terms = np.zeros(len(world.agents), dtype=np.float32)
        for i in range(len(world.agents)):
            for j in range(len(world.agents)):
                if i == j:
                    continue
                distance = np.linalg.norm(agent_positions[i] - agent_positions[j])
                min_distance = float(world.agents[i].size + world.agents[j].size)
                if distance < min_distance:
                    collision_terms[i] -= float(simple_spread_collision_coef)

        per_agent_reward = landmark_reward + collision_terms
        scaled_reward = per_agent_reward * float(simple_spread_reward_scale)
        collision_events = float((-collision_terms.sum()) / max(float(simple_spread_collision_coef), 1e-8))
        team_reward = float(np.mean(scaled_reward))
        return scaled_reward, landmark_reward, collision_events, collision_terms, team_reward

    def reset(self, seed=None):
        if seed is None:
            seed = self.seed
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        obs = self.env.reset(seed=seed)
        if isinstance(obs, tuple):
            obs = obs[0]
        self._update_positions()
        
        obs = self._transform_obs(obs)
        if debug_env_logs and not self._debug_printed:
            self._debug_print(obs)
            self._debug_printed = True
        return obs

    def _update_positions(self):
        # MPE2's env.state() is a concatenation of per-agent observations, not
        # a compact [agent_positions, ...] vector. Read the world state directly
        # so the dynamic communication graph uses real agent coordinates.
        world = self.env.unwrapped.world
        self.positions = np.stack(
            [np.asarray(agent.state.p_pos, dtype=np.float32) for agent in world.agents],
            axis=0,
        )

    def get_comm_matrix(self, stochastic: bool = True):
        pos = self.positions
        N = len(pos)
        C = np.zeros((N, N), dtype=np.float32)

        for i in range(N):
            for j in range(N):
                if i == j:
                    C[i][j] = 1.0
                    continue
                dist = np.linalg.norm(pos[i] - pos[j])
                if comm_link_model == "hard_threshold":
                    prob = 1.0 if dist <= comm_radius else 0.0
                elif dist <= comm_radius:
                    prob = 1.0
                else:
                    prob = float(np.exp(-comm_decay_alpha * max(0.0, dist - comm_radius)))
                if stochastic_topology and stochastic and comm_link_model != "hard_threshold":
                    C[i][j] = 1.0 if self.rng.uniform() < prob else 0.0
                else:
                    if comm_link_model == "hard_threshold":
                        C[i][j] = 1.0 if dist <= comm_radius else 0.0
                    else:
                        C[i][j] = prob
        return C

    def step(self, actions):
        # actions: dict(agent: int)
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        dones = {
            agent: terminations.get(agent, False) or truncations.get(agent, False)
            for agent in self.agents
        }
        self._update_positions()
        obs = self._transform_obs(obs)
        if simple_spread_reward_mode == "paper":
            (
                per_agent_reward,
                landmark_reward,
                collision_events,
                collision_terms,
                team_reward,
            ) = self._paper_rewards()
            rewards = {
                agent: float(per_agent_reward[idx])
                for idx, agent in enumerate(self.agents)
            }
            comm_metrics = self._comm_metrics()
            infos = {
                agent: {
                    **infos.get(agent, {}),
                    "team_reward": float(team_reward),
                    "paper_landmark_reward": float(landmark_reward),
                    "collision_count": float(collision_events),
                    "collision_term": float(collision_terms[idx]),
                    "connectivity_ratio": comm_metrics["connectivity_ratio"],
                    "zero_receivers": comm_metrics["zero_receivers"],
                    "per_agent_reward_before_share": float(per_agent_reward[idx]),
                }
                for idx, agent in enumerate(self.agents)
            }
        elif simple_spread_reward_mode == "global_collision":
            (
                team_reward,
                global_reward,
                collision_pairs,
                collision_terms,
                per_agent_reward,
            ) = self._shared_team_reward()
            rewards = {agent: team_reward for agent in self.agents}
            comm_metrics = self._comm_metrics()
            infos = {
                agent: {
                    **infos.get(agent, {}),
                    "team_reward": float(team_reward),
                    "global_reward": float(global_reward),
                    "collision_pairs": float(collision_pairs),
                    "collision_count": float(collision_pairs),
                    "collision_term": float(collision_terms[idx]),
                    "connectivity_ratio": comm_metrics["connectivity_ratio"],
                    "zero_receivers": comm_metrics["zero_receivers"],
                    "per_agent_reward_before_share": float(per_agent_reward[idx]),
                }
                for idx, agent in enumerate(self.agents)
            }
        elif simple_spread_reward_mode != "pettingzoo_mean":
            raise ValueError(
                f"Unknown SIMPLE_SPREAD_REWARD_MODE={simple_spread_reward_mode}. "
                f"Expected 'paper', 'global_collision' or 'pettingzoo_mean'."
            )
        return obs, rewards, dones, infos

    def close(self):
        return self.env.close()

    def get_state(self):
        return np.array(self.env.state(), dtype=np.float32).copy()

    def _comm_metrics(self):
        C = self.get_comm_matrix(stochastic=False)
        off_diag = C.copy()
        np.fill_diagonal(off_diag, 0.0)
        possible_links = max(1, num_agents * (num_agents - 1))
        receiver_mass = off_diag.sum(axis=0)
        return {
            "connectivity_ratio": float((off_diag > 1e-8).sum() / possible_links),
            "zero_receivers": float((receiver_mass <= 1e-8).sum()),
        }

    def _debug_print(self, obs):
        print("=== DEBUG: Agent order & positions ===")
        print("possible_agents:", self.env.possible_agents)

        state = np.array(self.env.state())
        print("env.state() first 10 entries:", state[:10])

        print("world agent positions:")
        for i, xy in enumerate(self.positions):
            print(f" agent {i}: {xy}")

        print("obs keys:", list(obs.keys()))
        for k in obs:
            print(f" obs[{k}][:6] =", obs[k][:6])

        print("obs_dim:", len(obs['agent_0']))
        print("agent_0 obs[:20]:", obs['agent_0'][:20])

        print("=====================================")

        x = np.array(obs['agent_0'])

        num_landmarks = num_agents  # simple_spread: landmarks = agents

        print("\n--- obs structure analysis (agent_0) ---")
        print("self vel + pos (0:4):", x[:4])

        lm_start = 4
        lm_end = lm_start + 2 * num_landmarks
        print(
            f"landmark rel pos ({lm_start}:{lm_end}) mean abs:",
            np.abs(x[lm_start:lm_end]).mean()
        )

        other_start = lm_end
        other_end = other_start + 2 * (num_agents - 1)
        print(
            f"other-agent rel pos ({other_start}:{other_end}) mean abs:",
            np.abs(x[other_start:other_end]).mean()
        )

        print("full obs len:", len(x))
        print("agent_0 other-agent slice (14:22):", obs["agent_0"][14:22])
        print("agent_0 tail slice (22:30):", obs["agent_0"][22:30])
        print("----------------------------------------\n")

    def _transform_obs(self, obs_dict):
        """
        Two observation modes for simple_spread:
        - full: keep the original PettingZoo observation
        - crop_distance: keep only self position (2) + distances to all landmarks (N)
        - partial_landmark: each agent only observes K landmark distances plus
          a visibility mask, making communication genuinely useful.
        """
        obs_mode = simple_spread_obs_mode
        if obs_crop_message and obs_mode == "full":
            # Backward compatibility for older commands that only set OBS_CROP_MESSAGE=true.
            obs_mode = "crop_distance"

        if obs_mode == "full":
            return {
                k: np.array(v, dtype=np.float32).copy()
                for k, v in obs_dict.items()
            }

        if obs_mode not in {"crop_distance", "partial_landmark"}:
            raise ValueError(
                f"Unknown SIMPLE_SPREAD_OBS_MODE={simple_spread_obs_mode}. "
                "Expected 'full', 'crop_distance', or 'partial_landmark'."
            )

        cropped = {}
        for k, v in obs_dict.items():
            x = np.array(v, dtype=np.float32).copy()
            self_pos = x[2:4]
            landmark_rel = x[4 : 4 + 2 * num_agents].reshape(num_agents, 2)
            landmark_dists = np.linalg.norm(landmark_rel, axis=1).astype(np.float32)

            if obs_mode == "crop_distance":
                cropped[k] = np.concatenate([self_pos, landmark_dists], axis=0).astype(np.float32)
                continue

            agent_idx = self._agent_index(k)
            visible_count = max(1, min(int(partial_visible_landmarks), num_agents))
            visible = np.zeros(num_agents, dtype=np.float32)
            for offset in range(visible_count):
                visible[(agent_idx + offset) % num_agents] = 1.0
            masked_dists = landmark_dists * visible
            cropped[k] = np.concatenate([self_pos, masked_dists, visible], axis=0).astype(np.float32)
        return cropped

    @staticmethod
    def _agent_index(agent_name):
        try:
            return int(str(agent_name).rsplit("_", 1)[-1])
        except (TypeError, ValueError):
            return 0
