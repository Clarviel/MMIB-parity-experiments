from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from MMIB.components.utils.misc import one_hot
from MMIB.config import (
    alpha_ent,
    alpha_ent_decay_steps,
    alpha_ent_end,
    alpha_ent_schedule,
    alpha_ib,
    actor_loss_mode,
    actor_adv_clip,
    actor_adv_norm,
    actor_batch_mode,
    actor_detach_msg,
    actor_skip_on_sat_recover,
    actor_update_interval,
    actor_warmup_steps,
    batch_size,
    beta_ib,
    critic_batch_mode,
    critic_huber_delta,
    critic_loss_type,
    critic_action_enum_chunk,
    critic_input_mode,
    critic_q_reg_coef,
    critic_target_clip,
    comm_encoder_lr_scale,
    encoder_surrogate_gain_coef,
    encoder_surrogate_gain_margin,
    encoder_surrogate_mode,
    encoder_detach_obs,
    encoder_update_interval,
    entropy_floor,
    entropy_floor_decay_steps,
    entropy_floor_end,
    entropy_floor_schedule,
    entropy_floor_coef,
    gamma,
    grad_norm_clip_actor,
    grad_norm_clip_critic,
    grad_norm_clip_mine,
    hidden_dim,
    ib_penalty_mode,
    ib_penalty_softplus_beta,
    ib_input_mode,
    encoder_value_input_mode,
    lr_actor,
    lr_critic,
    lr_mine,
    late_actor_update_interval,
    late_actor_lr_scale,
    late_critic_update_interval,
    late_critic_lr_scale,
    late_encoder_update_interval,
    late_encoder_lr_scale,
    late_mine_lr_scale,
    late_stability_step,
    msg_reg_coef,
    msg_sat_coef,
    msg_sat_thresh,
    msg_dim,
    mine_batch_mode,
    encoder_sync_mine_updates,
    mine_joint_updates,
    mine_low_estimate_patience,
    mine_low_estimate_threshold,
    mine_pretrain_steps,
    mine_recover_latest_updates,
    mine_recover_threshold,
    mine_recover_updates,
    mine_update_interval,
    mine_updates,
    num_agents,
    nonfinite_fail_fast_patience,
    paper_strict_mmib,
    skip_nonfinite_updates,
    sat_recover_beta_multiplier,
    sat_recover_batch_mode,
    sat_recover_extra_encoder_updates,
    sat_recover_extra_mine_updates,
    sat_recover_skip_critic_steps,
    sat_recover_ratio_threshold,
    target_action_mode,
    target_update_interval,
    target_update_mode,
    target_tau,
    critic_skip_on_sat_recover,
)
from MMIB.modules.critics import CentralCritic
from MMIB.modules.mi import MINE, clamp_mi_for_log, compute_mi, compute_mine_loss


@contextmanager
def frozen_params(*modules):
    previous = []
    for module in modules:
        flags = [p.requires_grad for p in module.parameters()]
        previous.append(flags)
        for p in module.parameters():
            p.requires_grad = False
    try:
        yield
    finally:
        for module, flags in zip(modules, previous):
            for p, flag in zip(module.parameters(), flags):
                p.requires_grad = flag


class MMIBLearner:
    def __init__(self, controller, act_dim, device, algo, state_dim=None):
        self.controller = controller
        self.act_dim = act_dim
        self.device = device
        self.algo = algo
        self.is_mmib_algo = algo == "mmib"
        self.state_dim = state_dim
        self.obs_dim = int(controller.obs_dim)
        self.critic_input_mode = critic_input_mode.lower()
        self.use_state_critic = self.critic_input_mode == "state" and state_dim is not None and state_dim > 0
        self.ib_feature_mode = ib_input_mode.lower()
        self.encoder_value_feature_mode = encoder_value_input_mode.lower()
        self.critic_uses_obs = self.critic_input_mode == "mean_field" and bool(paper_strict_mmib)
        self.critic_feature_dim = self.obs_dim if self.critic_uses_obs else hidden_dim
        self.ib_feature_dim = self.obs_dim if self.ib_feature_mode == "obs" else hidden_dim
        self.encoder_value_feature_dim = self.obs_dim if self.encoder_value_feature_mode == "obs" else hidden_dim

        self.critic1 = CentralCritic(
            act_dim,
            state_dim=state_dim,
            feature_dim=self.critic_feature_dim,
            input_mode=self.critic_input_mode,
        ).to(device)
        self.critic2 = CentralCritic(
            act_dim,
            state_dim=state_dim,
            feature_dim=self.critic_feature_dim,
            input_mode=self.critic_input_mode,
        ).to(device)
        self.critic1_target = CentralCritic(
            act_dim,
            state_dim=state_dim,
            feature_dim=self.critic_feature_dim,
            input_mode=self.critic_input_mode,
        ).to(device)
        self.critic2_target = CentralCritic(
            act_dim,
            state_dim=state_dim,
            feature_dim=self.critic_feature_dim,
            input_mode=self.critic_input_mode,
        ).to(device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        self.mine = MINE(input_dim=self.ib_feature_dim).to(device)
        self.encoder_value = nn.Sequential(
            nn.Linear(self.encoder_value_feature_dim + msg_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        ).to(device)
        self.encoder_value_h = nn.Sequential(
            nn.Linear(self.encoder_value_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        ).to(device)
        self.encoder_value_m = nn.Sequential(
            nn.Linear(msg_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        ).to(device)

        self.opt_actor = optim.Adam(self.controller.shared_actor.parameters(), lr=lr_actor)
        self.opt_obs = optim.Adam(self.controller.shared_obs.parameters(), lr=lr_actor)
        self.opt_comm = optim.Adam(
            self.controller.shared_comm.parameters(),
            lr=lr_actor * float(comm_encoder_lr_scale),
        )
        self.opt_encoder_value = optim.Adam(
            list(self.encoder_value.parameters())
            + list(self.encoder_value_h.parameters())
            + list(self.encoder_value_m.parameters()),
            lr=lr_actor,
        )
        self.opt_critic = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=lr_critic,
        )
        self.opt_mine = optim.Adam(self.mine.parameters(), lr=lr_mine)
        self.train_steps = 0
        self.last_target_update_step = 0
        self.last_mine_update_step = -mine_update_interval
        self.skip_critic_until_step = -1
        self.low_mi_streak = 0
        self.last_nonfinite_skip = {"critic": 0.0, "actor": 0.0, "encoder": 0.0, "mine": 0.0}
        self.consecutive_nonfinite_skip = {"critic": 0, "actor": 0, "encoder": 0, "mine": 0}

    @staticmethod
    def _is_finite_tensor(value):
        if isinstance(value, torch.Tensor):
            return torch.isfinite(value).all().item()
        return True

    def _should_skip_update(self, *values):
        if not skip_nonfinite_updates:
            return False
        return not all(self._is_finite_tensor(v) for v in values)

    def _mark_skip(self, key):
        self.last_nonfinite_skip[key] = 1.0
        self.consecutive_nonfinite_skip[key] += 1
        if nonfinite_fail_fast_patience > 0 and self.consecutive_nonfinite_skip[key] >= nonfinite_fail_fast_patience:
            raise RuntimeError(
                f"Fail-fast: {key} encountered non-finite values for "
                f"{self.consecutive_nonfinite_skip[key]} consecutive updates"
            )

    def _mark_success(self, key):
        self.last_nonfinite_skip[key] = 0.0
        self.consecutive_nonfinite_skip[key] = 0

    def checkpoint_state(self):
        return {
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "critic1_target": self.critic1_target.state_dict(),
            "critic2_target": self.critic2_target.state_dict(),
            "mine": self.mine.state_dict(),
            "encoder_value": self.encoder_value.state_dict(),
            "encoder_value_h": self.encoder_value_h.state_dict(),
            "encoder_value_m": self.encoder_value_m.state_dict(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_obs": self.opt_obs.state_dict(),
            "opt_comm": self.opt_comm.state_dict(),
            "opt_encoder_value": self.opt_encoder_value.state_dict(),
            "opt_critic": self.opt_critic.state_dict(),
            "opt_mine": self.opt_mine.state_dict(),
            "train_steps": self.train_steps,
            "last_target_update_step": self.last_target_update_step,
            "last_mine_update_step": self.last_mine_update_step,
            "low_mi_streak": self.low_mi_streak,
        }

    def load_checkpoint_state(self, state):
        if "critic1" in state:
            self.critic1.load_state_dict(state["critic1"])
            self.critic2.load_state_dict(state.get("critic2", state["critic1"]))
        elif "critic" in state:
            self.critic1.load_state_dict(state["critic"])
            self.critic2.load_state_dict(state["critic"])
        else:
            raise KeyError("Checkpoint is missing critic state")

        self.critic1_target.load_state_dict(state.get("critic1_target", self.critic1.state_dict()))
        self.critic2_target.load_state_dict(state.get("critic2_target", self.critic2.state_dict()))
        mine_loaded = True
        encoder_value_loaded = True
        encoder_value_h_loaded = True
        try:
            self.mine.load_state_dict(state["mine"])
        except RuntimeError as exc:
            mine_loaded = False
            print(f"[WARN] Skipping incompatible MINE checkpoint state: {exc}")
        if "encoder_value" in state:
            try:
                self.encoder_value.load_state_dict(state["encoder_value"])
            except RuntimeError as exc:
                encoder_value_loaded = False
                print(f"[WARN] Skipping incompatible encoder_value checkpoint state: {exc}")
        if "encoder_value_h" in state:
            try:
                self.encoder_value_h.load_state_dict(state["encoder_value_h"])
            except RuntimeError as exc:
                encoder_value_h_loaded = False
                print(f"[WARN] Skipping incompatible encoder_value_h checkpoint state: {exc}")
        if "encoder_value_m" in state:
            self.encoder_value_m.load_state_dict(state["encoder_value_m"])

        if "opt_actor" in state:
            self.opt_actor.load_state_dict(state["opt_actor"])
        if "opt_obs" in state:
            self.opt_obs.load_state_dict(state["opt_obs"])
        if "opt_comm" in state:
            self.opt_comm.load_state_dict(state["opt_comm"])
        if "opt_encoder_value" in state and encoder_value_loaded and encoder_value_h_loaded:
            try:
                self.opt_encoder_value.load_state_dict(state["opt_encoder_value"])
            except ValueError:
                pass
        if "opt_critic" in state:
            self.opt_critic.load_state_dict(state["opt_critic"])
        if "opt_mine" in state and mine_loaded:
            try:
                self.opt_mine.load_state_dict(state["opt_mine"])
            except ValueError:
                pass

        self.train_steps = state.get("train_steps", 0)
        self.last_target_update_step = state.get("last_target_update_step", 0)
        self.last_mine_update_step = state.get("last_mine_update_step", -mine_update_interval)
        self.low_mi_streak = state.get("low_mi_streak", 0)

    def _sample_batch(self, replay_buffer, mode):
        if mode == "latest":
            return replay_buffer.sample_latest(batch_size)
        if mode == "uniform":
            return replay_buffer.sample(batch_size)
        raise ValueError(f"Unknown batch sampling mode: {mode}")

    def _current_beta_ib(self, global_step):
        return max(float(beta_ib), 0.0)

    @staticmethod
    def _ib_penalty(ib_estimate):
        if ib_penalty_mode == "clamp_zero":
            return ib_estimate.clamp(min=0.0)
        if ib_penalty_mode == "softplus":
            beta = max(float(ib_penalty_softplus_beta), 1e-6)
            return F.softplus(ib_estimate * beta) / beta
        raise ValueError(f"Unknown ib_penalty_mode: {ib_penalty_mode}")

    @staticmethod
    def _scheduled_value(start, end, schedule, step, decay_steps):
        if schedule == "constant" or decay_steps <= 0:
            return start
        if schedule == "linear_decay":
            progress = min(max(step, 0) / float(decay_steps), 1.0)
            return start + (end - start) * progress
        raise ValueError(f"Unknown schedule: {schedule}")

    def _current_alpha_ent(self, global_step):
        return self._scheduled_value(alpha_ent, alpha_ent_end, alpha_ent_schedule, global_step, alpha_ent_decay_steps)

    def _current_entropy_floor(self, global_step):
        return self._scheduled_value(
            entropy_floor,
            entropy_floor_end,
            entropy_floor_schedule,
            global_step,
            entropy_floor_decay_steps,
        )

    @staticmethod
    def _current_update_interval(global_step, base_interval, late_interval):
        base_value = max(1, int(base_interval))
        late_value = max(1, int(late_interval)) if late_interval and late_interval > 0 else base_value
        if late_stability_step > 0 and global_step >= late_stability_step:
            return late_value
        return base_value

    @staticmethod
    def _current_lr_scale(global_step, late_scale):
        scale = float(late_scale) if late_scale and late_scale > 0 else 1.0
        if late_stability_step > 0 and global_step >= late_stability_step:
            return scale
        return 1.0

    @staticmethod
    def _set_optimizer_lr(optimizer, lr_value):
        for group in optimizer.param_groups:
            group["lr"] = lr_value

    def _apply_late_lr_schedule(self, global_step):
        actor_lr = lr_actor * self._current_lr_scale(global_step, late_actor_lr_scale)
        encoder_lr = lr_actor * self._current_lr_scale(global_step, late_encoder_lr_scale)
        comm_lr = encoder_lr * float(comm_encoder_lr_scale)
        critic_lr = lr_critic * self._current_lr_scale(global_step, late_critic_lr_scale)
        mine_lr = lr_mine * self._current_lr_scale(global_step, late_mine_lr_scale)
        self._set_optimizer_lr(self.opt_actor, actor_lr)
        self._set_optimizer_lr(self.opt_obs, encoder_lr)
        self._set_optimizer_lr(self.opt_comm, comm_lr)
        self._set_optimizer_lr(self.opt_encoder_value, encoder_lr)
        self._set_optimizer_lr(self.opt_critic, critic_lr)
        self._set_optimizer_lr(self.opt_mine, mine_lr)
        return actor_lr, encoder_lr, comm_lr, critic_lr, mine_lr

    def _select_target_actions(self, next_h_all, next_msg_all_b):
        batch_size_i = next_h_all.shape[0]
        dist = self.controller.action_dist_all(next_h_all, next_msg_all_b, target=True)
        if target_action_mode == "sample":
            next_actions = dist.sample()
        elif target_action_mode == "greedy":
            next_actions = dist.probs.argmax(dim=-1)
        else:
            raise ValueError(f"Unknown target_action_mode: {target_action_mode}")
        return one_hot(next_actions, self.act_dim).to(self.device).reshape(batch_size_i, num_agents, self.act_dim)

    def _encode_joint_inputs(self, obs_all_b, comm_mat_b, hidden_all_b=None, use_target=False):
        h_all, _ = self.controller.encode_obs_batch(obs_all_b, hidden_state=hidden_all_b, target=use_target)
        msg_all_b, _ = self.controller.encode_messages(h_all, comm_mat_b, self.algo, target=use_target)
        return h_all, msg_all_b

    def _build_agent_id_oh(self, batch_size_i, agent_idx):
        agent_id_vec = torch.full((batch_size_i,), agent_idx, device=self.device, dtype=torch.long)
        return one_hot(agent_id_vec, num_agents).to(self.device)

    def _select_agent_feature(self, mode, obs_all_b, h_all, agent_ids):
        batch_indices = torch.arange(agent_ids.shape[0], device=self.device)
        if mode == "obs":
            return obs_all_b[batch_indices, agent_ids, :]
        if mode == "h":
            return h_all[batch_indices, agent_ids, :]
        raise ValueError(f"Unknown feature mode: {mode}")

    def _critic_features(self, obs_all_b, h_all):
        return obs_all_b if self.critic_uses_obs else h_all

    def _encoder_value_loss(self, value_pred, returns_b):
        target_mean = returns_b.mean()
        target_std = returns_b.std(unbiased=False).clamp(min=1e-3)
        target_norm = (returns_b - target_mean) / target_std
        pred_norm = (value_pred - target_mean.detach()) / target_std.detach()
        return alpha_ib * F.smooth_l1_loss(pred_norm, target_norm.detach())

    def _encoder_value_forward(self, mode, h_feat, raw_msg, recv_msg):
        if mode in {"raw_hm", "raw_hm_gain"}:
            z = torch.cat([h_feat, raw_msg], dim=-1)
            return self.encoder_value(z).squeeze(-1)
        if mode in {"recv_hm", "recv_hm_gain"}:
            z = torch.cat([h_feat, recv_msg], dim=-1)
            return self.encoder_value(z).squeeze(-1)
        if mode == "m_only":
            return self.encoder_value_m(raw_msg).squeeze(-1)
        raise ValueError(f"Unknown encoder_surrogate_mode: {mode}")

    def _build_target_values(
        self,
        next_h_all,
        next_msg_all_b,
        rewards_b,
        dones_b,
        agent_id_oh,
        agent_idx,
        next_comm_mat_b,
        next_state_b=None,
    ):
        with torch.no_grad():
            next_act_all = self._select_target_actions(next_h_all, next_msg_all_b)
            next_oh = next_act_all[:, agent_idx, :]
            target_q1 = self.critic1_target(
                next_h_all, next_msg_all_b, next_oh, agent_id_oh, next_act_all, next_comm_mat_b, state=next_state_b
            ).squeeze(-1)
            target_q2 = self.critic2_target(
                next_h_all, next_msg_all_b, next_oh, agent_id_oh, next_act_all, next_comm_mat_b, state=next_state_b
            ).squeeze(-1)
            target_q = torch.min(target_q1, target_q2)
            target = rewards_b + gamma * (1.0 - dones_b) * target_q
            if critic_target_clip and critic_target_clip > 0:
                target = torch.clamp(target, min=-critic_target_clip, max=critic_target_clip)
        return target, next_act_all

    def _critic_loss_for_agent(self, batch, agent_idx, h_all=None, msg_all_b=None, next_h_all=None, next_msg_all_b=None):
        mask = batch["agent_id"] == agent_idx
        if mask.sum() == 0:
            return None

        comm_mat_b = batch["comm_mat"][mask]
        next_comm_mat_b = batch["next_comm_mat"][mask]
        state_b = batch["state"][mask] if self.use_state_critic and "state" in batch.keys() else None
        next_state_b = batch["next_state"][mask] if self.use_state_critic and "next_state" in batch.keys() else None
        actions_b = batch["action"][mask]
        rewards_b = batch["reward"][mask]
        dones_b = batch["done"][mask]
        act_all_b = batch["act_all"][mask]

        if h_all is None or msg_all_b is None or next_h_all is None or next_msg_all_b is None:
            obs_all_b = batch["obs_all"][mask]
            next_obs_all_b = batch["next_obs_all"][mask]
            obs_hidden_all_b = batch["obs_hidden_all"][mask]
            next_obs_hidden_all_b = batch["next_obs_hidden_all"][mask]
            with torch.no_grad():
                h_all, msg_all_b = self._encode_joint_inputs(
                    obs_all_b,
                    comm_mat_b,
                    hidden_all_b=obs_hidden_all_b,
                    use_target=False,
                )
                next_h_all, next_msg_all_b = self._encode_joint_inputs(
                    next_obs_all_b,
                    next_comm_mat_b,
                    hidden_all_b=next_obs_hidden_all_b,
                    use_target=True,
                )
        else:
            h_all = h_all[mask]
            msg_all_b = msg_all_b[mask]
            next_h_all = next_h_all[mask]
            next_msg_all_b = next_msg_all_b[mask]

        act_oh = one_hot(actions_b, self.act_dim).to(self.device)
        agent_id_oh = self._build_agent_id_oh(actions_b.shape[0], agent_idx)

        q1 = self.critic1(h_all, msg_all_b, act_oh, agent_id_oh, act_all_b, comm_mat_b, state=state_b).squeeze(-1)
        q2 = self.critic2(h_all, msg_all_b, act_oh, agent_id_oh, act_all_b, comm_mat_b, state=state_b).squeeze(-1)
        q_taken = torch.min(q1, q2)
        target, _ = self._build_target_values(
            next_h_all, next_msg_all_b, rewards_b, dones_b, agent_id_oh, agent_idx, next_comm_mat_b, next_state_b
        )

        td_err1 = target - q1
        td_err2 = target - q2
        if critic_loss_type == "huber":
            loss1 = self._huber_loss(td_err1, critic_huber_delta)
            loss2 = self._huber_loss(td_err2, critic_huber_delta)
        elif critic_loss_type == "mse":
            loss1 = td_err1.pow(2).mean()
            loss2 = td_err2.pow(2).mean()
        else:
            raise ValueError(f"Unknown critic_loss_type: {critic_loss_type}")
        q_reg_loss = critic_q_reg_coef * (q1.pow(2).mean() + q2.pow(2).mean())
        loss = loss1 + loss2 + q_reg_loss
        return {
            "loss": loss,
            "q_reg_loss": q_reg_loss.item(),
            "td_error_abs": 0.5 * (td_err1.abs().mean().item() + td_err2.abs().mean().item()),
            "q_target_gap": (target - q_taken).abs().mean().item(),
            "target_mean": target.mean().item(),
            "q_taken_mean": q_taken.mean().item(),
        }

    @staticmethod
    def _huber_loss(td_err, delta):
        abs_err = td_err.abs()
        quadratic = torch.minimum(abs_err, torch.tensor(delta, device=td_err.device, dtype=td_err.dtype))
        linear = abs_err - quadratic
        return (0.5 * quadratic.pow(2) + delta * linear).mean()

    def _actor_loss_for_agent(
        self,
        batch,
        agent_idx,
        current_beta_ib,
        current_alpha_ent,
        current_entropy_floor,
        h_all=None,
        msg_all_b=None,
        critic_all=None,
        act_all_b=None,
        comm_mat_b=None,
        state_b=None,
    ):
        mask = batch["agent_id"] == agent_idx
        if mask.sum() == 0:
            return None

        if h_all is None or msg_all_b is None or act_all_b is None or comm_mat_b is None:
            obs_all_b = batch["obs_all"][mask]
            obs_hidden_all_b = batch["obs_hidden_all"][mask]
            comm_mat_b = batch["comm_mat"][mask]
            state_b = batch["state"][mask] if self.use_state_critic and "state" in batch.keys() else None
            act_all_b = batch["act_all"][mask]
            h_all, msg_all_b = self._encode_joint_inputs(
                obs_all_b,
                comm_mat_b,
                hidden_all_b=obs_hidden_all_b,
                use_target=False,
            )
            critic_all = self._critic_features(obs_all_b, h_all)
        else:
            h_all = h_all[mask]
            msg_all_b = msg_all_b[mask]
            critic_all = critic_all[mask] if critic_all is not None else h_all
            act_all_b = act_all_b[mask]
            comm_mat_b = comm_mat_b[mask]
            state_b = state_b[mask] if state_b is not None else None

        batch_size_i = h_all.shape[0]
        h = h_all[:, agent_idx, :]
        msg_aggr_b = msg_all_b[:, agent_idx, :]
        agent_id_oh = self._build_agent_id_oh(batch_size_i, agent_idx)

        dist = self.controller.agents[agent_idx].act(h, msg_aggr_b, agent_id_oh=agent_id_oh)
        probs = dist.probs.clamp(min=1e-8)
        log_probs = torch.log(probs)
        entropy = dist.entropy().mean()

        with torch.no_grad():
            q_all = self._enumerate_actions(critic_all, msg_all_b, act_all_b, comm_mat_b, agent_id_oh, agent_idx, state_b)
        q_baseline = (probs * q_all).sum(dim=-1, keepdim=True)
        advantage = q_all - q_baseline
        if actor_adv_norm:
            adv_mean = advantage.mean(dim=-1, keepdim=True)
            adv_std = advantage.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-6)
            advantage = (advantage - adv_mean) / adv_std
        if actor_adv_clip > 0:
            advantage = advantage.clamp(min=-actor_adv_clip, max=actor_adv_clip)

        if actor_loss_mode == "expected_q":
            policy_loss = -(probs * advantage.detach()).sum(dim=-1).mean()
        elif actor_loss_mode == "policy_gradient":
            weighted_log_probs = probs * log_probs
            policy_loss = -(weighted_log_probs * advantage.detach()).sum(dim=-1).mean()
        else:
            raise ValueError(
                f"Unknown ACTOR_LOSS_MODE={actor_loss_mode}. "
                "Expected 'expected_q' or 'policy_gradient'."
            )
        entropy_floor_loss = torch.relu(torch.as_tensor(current_entropy_floor, device=self.device) - entropy)
        actor_loss = policy_loss - current_alpha_ent * entropy + entropy_floor_coef * entropy_floor_loss
        policy_max_prob = probs.max(dim=-1).values.mean()
        active_action_count = (probs > 0.05).float().sum(dim=-1).mean()

        return {
            "actor_loss": actor_loss,
            "entropy": entropy,
            "advantage_abs_mean": advantage.abs().mean(),
            "entropy_floor_gap": entropy_floor_loss,
            "policy_max_prob": policy_max_prob,
            "active_action_count": active_action_count,
        }

    def _encoder_loss_for_agent(self, batch, agent_idx, current_beta_ib, h_all=None, msg_all_b=None, raw_all_b=None):
        mask = batch["agent_id"] == agent_idx
        if mask.sum() == 0:
            return None

        returns_b = batch["return_to_go"][mask]
        if h_all is None or msg_all_b is None or raw_all_b is None:
            obs_all_b = batch["obs_all"][mask]
            obs_hidden_all_b = batch["obs_hidden_all"][mask]
            comm_mat_b = batch["comm_mat"][mask]
            h_all, _ = self.controller.encode_obs_batch(
                obs_all_b,
                hidden_state=obs_hidden_all_b,
                target=False,
            )
            msg_all_b, raw_all_b = self.controller.encode_messages(h_all, comm_mat_b, self.algo, target=False)
        else:
            h_all = h_all[mask]
            msg_all_b = msg_all_b[mask]
            raw_all_b = raw_all_b[mask]
        obs_b = batch["obs"][mask]
        h_b = h_all[:, agent_idx, :]
        value_feat = obs_b if self.encoder_value_feature_mode == "obs" else h_b
        ib_feat = obs_b if self.ib_feature_mode == "obs" else h_b
        recv_msg = msg_all_b[:, agent_idx, :]
        raw_msg = raw_all_b[:, agent_idx, :]
        value_loss_h_baseline = raw_msg.new_zeros(())
        gain_loss = raw_msg.new_zeros(())
        value_pred = self._encoder_value_forward(encoder_surrogate_mode, value_feat, raw_msg, recv_msg)
        value_loss_raw = self._encoder_value_loss(value_pred, returns_b)
        value_loss = value_loss_raw
        if encoder_surrogate_mode in {"raw_hm_gain", "recv_hm_gain"}:
            value_pred_h = self.encoder_value_h(value_feat).squeeze(-1)
            value_loss_h_baseline = self._encoder_value_loss(value_pred_h, returns_b)
            gain_loss = F.relu(value_loss_raw - value_loss_h_baseline + float(encoder_surrogate_gain_margin))
            value_loss = value_loss_raw + float(encoder_surrogate_gain_coef) * gain_loss
        ib_loss = torch.tensor(0.0, device=self.device)
        ib_estimate = torch.tensor(0.0, device=self.device)
        ib_estimate_log = torch.tensor(0.0, device=self.device)
        ib_penalty = torch.tensor(0.0, device=self.device)
        effective_beta = torch.tensor(float(current_beta_ib), device=self.device)
        msg_sat_ratio = (raw_msg.abs() > msg_sat_thresh).float().mean()
        if self.is_mmib_algo and float(current_beta_ib) > 0.0:
            with frozen_params(self.mine):
                ib_estimate = compute_mi(self.mine, ib_feat, raw_msg)
                ib_estimate_log = clamp_mi_for_log(ib_estimate.detach())
                ib_penalty = self._ib_penalty(ib_estimate)
                ib_loss = effective_beta * ib_penalty
        msg_reg_loss = raw_msg.new_zeros(())
        msg_sat_loss = raw_msg.new_zeros(())

        return {
            "encoder_loss": value_loss + ib_loss + msg_reg_loss + msg_sat_loss,
            "encoder_value_loss": value_loss,
            "encoder_value_loss_raw": value_loss_raw,
            "encoder_value_loss_h_baseline": value_loss_h_baseline,
            "encoder_gain_loss": gain_loss,
            "encoder_ib_loss": ib_loss,
            "encoder_ib_penalty": ib_penalty,
            "encoder_mi_estimate": ib_estimate_log,
            "encoder_effective_beta": effective_beta,
            "encoder_msg_reg_loss": msg_reg_loss,
            "encoder_msg_sat_ratio": msg_sat_ratio,
            "encoder_msg_sat_loss": msg_sat_loss,
        }

    def _run_saturation_recovery(self, replay_buffer, current_beta_ib, encoder_msg_sat_ratio):
        metrics = {
            "sat_recover_triggered": 0.0,
            "sat_recover_mine_estimate": 0.0,
            "sat_recover_encoder_loss": 0.0,
            "sat_recover_encoder_sat_ratio": 0.0,
        }
        if not self.is_mmib_algo or float(current_beta_ib) <= 0.0:
            return metrics
        if encoder_msg_sat_ratio < sat_recover_ratio_threshold:
            return metrics

        metrics["sat_recover_triggered"] = 1.0

        if sat_recover_extra_mine_updates > 0 and len(replay_buffer) >= batch_size:
            mi_values = []
            for _ in range(sat_recover_extra_mine_updates):
                recover_batch = self._sample_batch(replay_buffer, sat_recover_batch_mode)
                _, mi_estimate = self._mine_update_from_batch(recover_batch)
                mi_values.append(mi_estimate)
            if mi_values:
                metrics["sat_recover_mine_estimate"] = float(sum(mi_values) / len(mi_values))

        if sat_recover_extra_encoder_updates > 0 and len(replay_buffer) >= batch_size:
            enc_losses = []
            sat_ratios = []
            recover_beta = min(current_beta_ib * sat_recover_beta_multiplier, beta_ib_max)
            for _ in range(sat_recover_extra_encoder_updates):
                encoder_batch = self._sample_batch(replay_buffer, sat_recover_batch_mode)
                enc_loss, _, _, _, _, _, _, _, _, _, enc_sat_ratio, _, _ = self._update_encoder(
                    encoder_batch, recover_beta
                )
                enc_losses.append(enc_loss)
                sat_ratios.append(enc_sat_ratio)
            if enc_losses:
                metrics["sat_recover_encoder_loss"] = float(sum(enc_losses) / len(enc_losses))
            if sat_ratios:
                metrics["sat_recover_encoder_sat_ratio"] = float(sum(sat_ratios) / len(sat_ratios))

        return metrics

    def _estimate_batch_msg_sat_ratio(self, batch):
        with torch.no_grad():
            obs_all_b = batch["obs_all"]
            obs_hidden_all_b = batch["obs_hidden_all"]
            comm_mat_b = batch["comm_mat"]
            h_all, _ = self.controller.encode_obs_batch(
                obs_all_b,
                hidden_state=obs_hidden_all_b,
                target=False,
            )
            _, raw_all_b = self.controller.encode_messages(h_all, comm_mat_b, self.algo, target=False)
            return float((raw_all_b.abs() > msg_sat_thresh).float().mean().item())

    def _maybe_update_targets(self):
        if target_update_mode == "soft":
            self._soft_update_critics()
            self.controller.soft_update_targets(target_tau)
            return
        if target_update_mode == "hard":
            if self.train_steps - self.last_target_update_step >= target_update_interval:
                self.critic1_target.load_state_dict(self.critic1.state_dict())
                self.critic2_target.load_state_dict(self.critic2.state_dict())
                target_agent = self.controller.target_agents[0]
                agent = self.controller.agents[0]
                target_agent.actor.load_state_dict(agent.actor.state_dict())
                target_agent.obs_encoder.load_state_dict(agent.obs_encoder.state_dict())
                target_agent.comm_encoder.load_state_dict(agent.comm_encoder.state_dict())
                self.controller._set_target_eval()
                self.last_target_update_step = self.train_steps
            return
        raise ValueError(f"Unknown target_update_mode: {target_update_mode}")

    def mine_update(self, replay_buffer):
        batch = self._sample_batch(replay_buffer, mine_batch_mode)
        return self._mine_update_from_batch(batch)

    def _mine_update_from_replay(self, replay_buffer, mode):
        batch = self._sample_batch(replay_buffer, mode)
        return self._mine_update_from_batch(batch)

    def _mine_update_from_batch(self, batch):
        with torch.no_grad():
            batch_indices = torch.arange(batch["agent_id"].shape[0], device=self.device)
            agent_ids = batch["agent_id"]
            prev_hidden = batch["obs_hidden_all"][batch_indices, agent_ids, :]
            h_batch = self.controller.agents[0].encode_obs(batch["obs"], hidden_state=prev_hidden)
            mine_input = batch["obs"] if self.ib_feature_mode == "obs" else h_batch
            msg_raw = self.controller.agents[0].encode_msg(h_batch)
        mi_estimate, loss = compute_mine_loss(self.mine, mine_input.detach(), msg_raw.detach())
        if self._should_skip_update(mi_estimate, loss):
            self._mark_skip("mine")
            self.opt_mine.zero_grad(set_to_none=True)
            return 0.0, 0.0
        self._mark_success("mine")
        self.opt_mine.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.mine.parameters(), max_norm=grad_norm_clip_mine)
        self.opt_mine.step()
        return loss.item(), float(mi_estimate.item())

    def _sync_mine_with_encoder_batch(self, batch):
        if not self.is_mmib_algo or encoder_sync_mine_updates <= 0:
            return 0.0, 0.0
        if encoder_sync_sat_ratio_threshold <= 1.0:
            batch_sat_ratio = self._estimate_batch_msg_sat_ratio(batch)
            if batch_sat_ratio >= encoder_sync_sat_ratio_threshold:
                return 0.0, 0.0
        losses = []
        mi_values = []
        for _ in range(encoder_sync_mine_updates):
            loss_value, mi_value = self._mine_update_from_batch(batch)
            losses.append(loss_value)
            mi_values.append(mi_value)
        return float(sum(losses) / len(losses)), float(sum(mi_values) / len(mi_values))

    def maybe_pretrain_mine(self, replay_buffer, global_step):
        losses = []
        if not self.is_mmib_algo or beta_ib <= 0 or len(replay_buffer) < batch_size:
            return losses
        if global_step - self.last_mine_update_step < mine_update_interval:
            return losses
        updates = mine_updates if global_step < mine_pretrain_steps else mine_joint_updates
        if updates <= 0:
            return losses
        self.last_mine_update_step = global_step
        for _ in range(updates):
            losses.append(self._mine_update_from_replay(replay_buffer, mine_batch_mode))
        if global_step >= mine_pretrain_steps and losses:
            mean_mi_estimate = sum(mi for _, mi in losses) / len(losses)
            if mine_recover_updates > 0 and mean_mi_estimate < mine_recover_threshold:
                for _ in range(mine_recover_updates):
                    losses.append(self._mine_update_from_replay(replay_buffer, mine_batch_mode))
            if mine_low_estimate_threshold > 0:
                if mean_mi_estimate < mine_low_estimate_threshold:
                    self.low_mi_streak += 1
                else:
                    self.low_mi_streak = 0
                if (
                    mine_recover_latest_updates > 0
                    and mine_low_estimate_patience > 0
                    and self.low_mi_streak >= mine_low_estimate_patience
                ):
                    for _ in range(mine_recover_latest_updates):
                        losses.append(self._mine_update_from_replay(replay_buffer, "latest"))
        return losses

    def actor_critic_update(self, replay_buffer, global_step=None):
        self.train_steps += 1
        if global_step is None:
            global_step = self.train_steps
        current_beta_ib = self._current_beta_ib(global_step)
        current_alpha_ent = self._current_alpha_ent(global_step)
        current_entropy_floor = self._current_entropy_floor(global_step)
        current_actor_lr, current_encoder_lr, current_comm_lr, current_critic_lr, current_mine_lr = self._apply_late_lr_schedule(global_step)
        current_actor_update_interval = self._current_update_interval(
            global_step, actor_update_interval, late_actor_update_interval
        )
        current_encoder_update_interval = self._current_update_interval(
            global_step, encoder_update_interval, late_encoder_update_interval
        )
        current_critic_update_interval = self._current_update_interval(
            global_step, 1, late_critic_update_interval
        )
        metrics = {
            "critic_loss": 0.0,
            "critic_grad_norm": 0.0,
            "critic_q_reg_loss": 0.0,
            "critic_td_error_abs": 0.0,
            "critic_q_target_gap": 0.0,
            "target_mean": 0.0,
            "q_taken_mean": 0.0,
            "beta_ib_current": current_beta_ib,
            "alpha_ent_current": current_alpha_ent,
            "entropy_floor_current": current_entropy_floor,
            "actor_updated": 0.0,
            "actor_skipped_due_to_sat": 0.0,
            "encoder_updated": 0.0,
            "sat_recover_triggered": 0.0,
            "encoder_sync_mine_loss": 0.0,
            "encoder_sync_mine_estimate": 0.0,
            "encoder_value_loss_h_baseline": 0.0,
            "encoder_gain_loss": 0.0,
            "critic_skipped_due_to_sat": 0.0,
            "late_actor_update_interval": float(current_actor_update_interval),
            "late_encoder_update_interval": float(current_encoder_update_interval),
            "late_critic_update_interval": float(current_critic_update_interval),
            "actor_lr_current": float(current_actor_lr),
            "encoder_lr_current": float(current_encoder_lr),
            "comm_lr_current": float(current_comm_lr),
            "critic_lr_current": float(current_critic_lr),
            "mine_lr_current": float(current_mine_lr),
            "critic_updated": 0.0,
            "critic_nonfinite_skipped": 0.0,
            "actor_nonfinite_skipped": 0.0,
            "encoder_nonfinite_skipped": 0.0,
            "mine_nonfinite_skipped": 0.0,
        }
        self.last_nonfinite_skip = {"critic": 0.0, "actor": 0.0, "encoder": 0.0, "mine": 0.0}
        skip_critic_update = (
            (critic_skip_on_sat_recover and self.train_steps <= self.skip_critic_until_step)
            or (self.train_steps % current_critic_update_interval != 0)
        )
        if skip_critic_update:
            metrics["critic_skipped_due_to_sat"] = 1.0
        else:
            critic_batch = self._sample_batch(replay_buffer, critic_batch_mode)
            critic_loss, critic_grad_norm, target_mean, q_taken_mean, critic_q_reg_loss, td_error_abs, q_target_gap = self._update_critic(critic_batch)
            metrics.update(
                {
                    "critic_loss": critic_loss,
                    "critic_grad_norm": critic_grad_norm,
                    "critic_q_reg_loss": critic_q_reg_loss,
                    "critic_td_error_abs": td_error_abs,
                    "critic_q_target_gap": q_target_gap,
                    "target_mean": target_mean,
                    "q_taken_mean": q_taken_mean,
                    "critic_updated": 1.0,
                }
            )
        actor_due = global_step >= actor_warmup_steps and self.train_steps % current_actor_update_interval == 0
        encoder_due = (
            self.is_mmib_algo
            and global_step >= actor_warmup_steps
            and self.train_steps % current_encoder_update_interval == 0
        )
        skip_actor_update = False
        encoder_batch = None
        enc_msg_sat_ratio = 0.0
        if encoder_due:
            encoder_batch = self._sample_batch(replay_buffer, actor_batch_mode)
            sync_mine_loss, sync_mine_estimate = self._sync_mine_with_encoder_batch(encoder_batch)
            metrics.update(
                {
                    "encoder_sync_mine_loss": sync_mine_loss,
                    "encoder_sync_mine_estimate": sync_mine_estimate,
                }
            )
        if encoder_due:
            (
                enc_loss,
                enc_value_loss,
                enc_value_loss_raw,
                enc_value_loss_h_baseline,
                enc_gain_loss,
                enc_ib_loss,
                enc_ib_penalty,
                enc_mi_estimate,
                enc_effective_beta,
                enc_msg_reg_loss,
                enc_msg_sat_ratio,
                enc_msg_sat_loss,
                enc_grad_norm,
            ) = self._update_encoder(
                encoder_batch,
                current_beta_ib,
            )
            metrics.update(
                {
                    "encoder_loss": enc_loss,
                    "encoder_value_loss": enc_value_loss,
                    "encoder_value_loss_raw": enc_value_loss_raw,
                    "encoder_value_loss_h_baseline": enc_value_loss_h_baseline,
                    "encoder_gain_loss": enc_gain_loss,
                    "ib_loss": enc_ib_loss,
                    "encoder_ib_loss": enc_ib_loss,
                    "encoder_ib_penalty": enc_ib_penalty,
                    "encoder_mi_estimate": enc_mi_estimate,
                    "encoder_effective_beta": enc_effective_beta,
                    "encoder_msg_reg_loss": enc_msg_reg_loss,
                    "encoder_msg_sat_ratio": enc_msg_sat_ratio,
                    "encoder_msg_sat_loss": enc_msg_sat_loss,
                    "encoder_grad_norm": enc_grad_norm,
                    "encoder_updated": 1.0,
                }
            )
            metrics["encoder_nonfinite_skipped"] = self.last_nonfinite_skip["encoder"]

        if encoder_due:
            sat_metrics = self._run_saturation_recovery(
                replay_buffer,
                current_beta_ib,
                enc_msg_sat_ratio,
            )
            metrics.update(sat_metrics)
            if sat_metrics["sat_recover_triggered"] > 0.0 and critic_skip_on_sat_recover and sat_recover_skip_critic_steps > 0:
                self.skip_critic_until_step = max(self.skip_critic_until_step, self.train_steps + sat_recover_skip_critic_steps)
            skip_actor_update = actor_skip_on_sat_recover and sat_metrics["sat_recover_triggered"] > 0.0
        if actor_due:
            if skip_actor_update:
                metrics["actor_skipped_due_to_sat"] = 1.0
            else:
                actor_batch = self._sample_batch(replay_buffer, actor_batch_mode)
                actor_loss, actor_grad_norm, policy_entropy, advantage_abs_mean, entropy_floor_gap, policy_max_prob, active_action_count = self._update_actor(
                    actor_batch,
                    current_beta_ib,
                    current_alpha_ent,
                    current_entropy_floor,
                )
                metrics.update(
                    {
                        "actor_loss": actor_loss,
                        "actor_advantage_abs_mean": advantage_abs_mean,
                        "actor_entropy_floor_gap": entropy_floor_gap,
                        "actor_grad_norm": actor_grad_norm,
                        "policy_entropy": policy_entropy,
                        "policy_max_prob": policy_max_prob,
                        "policy_active_action_count": active_action_count,
                        "actor_updated": 1.0,
                    }
                )
                metrics["actor_nonfinite_skipped"] = self.last_nonfinite_skip["actor"]
        metrics["critic_nonfinite_skipped"] = self.last_nonfinite_skip["critic"]
        metrics["mine_nonfinite_skipped"] = self.last_nonfinite_skip["mine"]
        return metrics

    def _update_critic(self, batch):
        with torch.no_grad():
            h_all, msg_all_b = self._encode_joint_inputs(
                batch["obs_all"],
                batch["comm_mat"],
                hidden_all_b=batch["obs_hidden_all"],
                use_target=False,
            )
            next_h_all, next_msg_all_b = self._encode_joint_inputs(
                batch["next_obs_all"],
                batch["next_comm_mat"],
                hidden_all_b=batch["next_obs_hidden_all"],
                use_target=True,
            )
        critic_all = self._critic_features(batch["obs_all"], h_all)
        next_critic_all = self._critic_features(batch["next_obs_all"], next_h_all)

        state_b = batch["state"] if self.use_state_critic and "state" in batch.keys() else None
        next_state_b = batch["next_state"] if self.use_state_critic and "next_state" in batch.keys() else None
        act_oh = one_hot(batch["action"], self.act_dim).to(self.device)
        agent_id_oh = one_hot(batch["agent_id"], num_agents).to(self.device)

        q1 = self.critic1(critic_all, msg_all_b, act_oh, agent_id_oh, batch["act_all"], batch["comm_mat"], state=state_b).squeeze(-1)
        q2 = self.critic2(critic_all, msg_all_b, act_oh, agent_id_oh, batch["act_all"], batch["comm_mat"], state=state_b).squeeze(-1)
        q_taken = torch.min(q1, q2)
        with torch.no_grad():
            next_act_all = self._select_target_actions(next_h_all, next_msg_all_b)
            next_act_oh = (next_act_all * agent_id_oh.unsqueeze(-1)).sum(dim=1)
            target_q1 = self.critic1_target(
                next_critic_all, next_msg_all_b, next_act_oh, agent_id_oh, next_act_all, batch["next_comm_mat"], state=next_state_b
            ).squeeze(-1)
            target_q2 = self.critic2_target(
                next_critic_all, next_msg_all_b, next_act_oh, agent_id_oh, next_act_all, batch["next_comm_mat"], state=next_state_b
            ).squeeze(-1)
            target_q = torch.min(target_q1, target_q2)
            target = batch["reward"] + gamma * (1.0 - batch["done"]) * target_q
            if critic_target_clip and critic_target_clip > 0:
                target = torch.clamp(target, min=-critic_target_clip, max=critic_target_clip)

        td_err1 = target - q1
        td_err2 = target - q2
        if critic_loss_type == "huber":
            loss1 = self._huber_loss(td_err1, critic_huber_delta)
            loss2 = self._huber_loss(td_err2, critic_huber_delta)
        elif critic_loss_type == "mse":
            loss1 = td_err1.pow(2).mean()
            loss2 = td_err2.pow(2).mean()
        else:
            raise ValueError(f"Unknown critic_loss_type: {critic_loss_type}")
        q_reg_loss = critic_q_reg_coef * (q1.pow(2).mean() + q2.pow(2).mean())
        critic_loss_mean = loss1 + loss2 + q_reg_loss
        target_mean = target.mean()
        q_taken_mean = q_taken.mean()
        td_error_abs = 0.5 * (td_err1.abs().mean() + td_err2.abs().mean())
        q_target_gap = (target - q_taken).abs().mean()
        if self._should_skip_update(
            critic_loss_mean,
            target_mean,
            q_taken_mean,
        ):
            self._mark_skip("critic")
            self.opt_critic.zero_grad(set_to_none=True)
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self._mark_success("critic")
        self.opt_critic.zero_grad()
        critic_loss_mean.backward()
        critic_grad_norm = torch.nn.utils.clip_grad_norm_(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            max_norm=grad_norm_clip_critic,
        )
        self.opt_critic.step()
        self._maybe_update_targets()
        return (
            float(critic_loss_mean.item()),
            float(critic_grad_norm),
            float(target_mean.item()),
            float(q_taken_mean.item()),
            float(q_reg_loss.item()),
            float(td_error_abs.item()),
            float(q_target_gap.item()),
        )

    def _update_actor(self, batch, current_beta_ib, current_alpha_ent, current_entropy_floor):
        h_all, msg_all_b = self._encode_joint_inputs(
            batch["obs_all"],
            batch["comm_mat"],
            hidden_all_b=batch["obs_hidden_all"],
            use_target=False,
        )
        if actor_detach_msg:
            # Match the simplified training loop: actor learns from received
            # messages, but does not directly rewrite the message encoder.
            msg_all_b = msg_all_b.detach()
        critic_all = self._critic_features(batch["obs_all"], h_all)
        actor_loss_total = torch.tensor(0.0, device=self.device)
        entropy_total = torch.tensor(0.0, device=self.device)
        advantage_total = torch.tensor(0.0, device=self.device)
        entropy_gap_total = torch.tensor(0.0, device=self.device)
        max_prob_total = torch.tensor(0.0, device=self.device)
        active_action_count_total = torch.tensor(0.0, device=self.device)
        agent_masks = [(batch["agent_id"] == i) for i in range(num_agents)]

        with frozen_params(self.critic1, self.critic2):
            for agent_idx in range(num_agents):
                actor_result = self._actor_loss_for_agent(
                    batch,
                    agent_idx,
                    current_beta_ib,
                    current_alpha_ent,
                    current_entropy_floor,
                    h_all=h_all,
                    msg_all_b=msg_all_b,
                    critic_all=critic_all,
                    act_all_b=batch["act_all"],
                    comm_mat_b=batch["comm_mat"],
                    state_b=batch["state"] if self.use_state_critic and "state" in batch.keys() else None,
                )
                if actor_result is None:
                    continue
                actor_loss_total = actor_loss_total + actor_result["actor_loss"]
                entropy_total = entropy_total + actor_result["entropy"]
                advantage_total = advantage_total + actor_result["advantage_abs_mean"]
                entropy_gap_total = entropy_gap_total + actor_result["entropy_floor_gap"]
                max_prob_total = max_prob_total + actor_result["policy_max_prob"]
                active_action_count_total = active_action_count_total + actor_result["active_action_count"]

        total_actor_loss = actor_loss_total
        if self._should_skip_update(
            total_actor_loss,
            entropy_total,
            advantage_total,
            entropy_gap_total,
            max_prob_total,
            active_action_count_total,
        ):
            self._mark_skip("actor")
            self.opt_actor.zero_grad(set_to_none=True)
            self.opt_obs.zero_grad(set_to_none=True)
            self.opt_comm.zero_grad(set_to_none=True)
            n_agents_updated = max(1, sum(int(mask.sum() > 0) for mask in agent_masks))
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self._mark_success("actor")
        self.opt_actor.zero_grad()
        self.opt_obs.zero_grad()
        self.opt_comm.zero_grad()
        total_actor_loss.backward()
        actor_grad_norm = torch.nn.utils.clip_grad_norm_(
            list(self.controller.shared_actor.parameters())
            + list(self.controller.shared_obs.parameters())
            + list(self.controller.shared_comm.parameters()),
            max_norm=grad_norm_clip_actor,
        )
        self.opt_actor.step()
        self.opt_obs.step()
        self.opt_comm.step()
        n_agents_updated = max(1, sum(int(mask.sum() > 0) for mask in agent_masks))
        return (
            float(actor_loss_total.item()),
            float(actor_grad_norm),
            float((entropy_total / n_agents_updated).item()),
            float((advantage_total / n_agents_updated).item()),
            float((entropy_gap_total / n_agents_updated).item()),
            float((max_prob_total / n_agents_updated).item()),
            float((active_action_count_total / n_agents_updated).item()),
        )

    def _update_encoder(self, batch, current_beta_ib):
        h_all, _ = self.controller.encode_obs_batch(
            batch["obs_all"],
            hidden_state=batch["obs_hidden_all"],
            target=False,
        )
        if encoder_detach_obs:
            # Keep the observation representation stable during the encoder
            # objective; this update should mainly shape the communication path.
            h_all = h_all.detach()
        msg_all_b, raw_all_b = self.controller.encode_messages(h_all, batch["comm_mat"], self.algo, target=False)

        batch_indices = torch.arange(batch["agent_id"].shape[0], device=self.device)
        agent_ids = batch["agent_id"]
        value_feat = self._select_agent_feature(self.encoder_value_feature_mode, batch["obs_all"], h_all, agent_ids)
        ib_feat = self._select_agent_feature(self.ib_feature_mode, batch["obs_all"], h_all, agent_ids)
        recv_msg = msg_all_b[batch_indices, agent_ids, :]
        raw_msg = raw_all_b[batch_indices, agent_ids, :]

        value_loss_h_baseline = raw_msg.new_zeros(())
        gain_loss = raw_msg.new_zeros(())
        value_pred = self._encoder_value_forward(encoder_surrogate_mode, value_feat, raw_msg, recv_msg)
        value_loss_raw = self._encoder_value_loss(value_pred, batch["return_to_go"])
        value_loss = value_loss_raw
        if encoder_surrogate_mode in {"raw_hm_gain", "recv_hm_gain"}:
            value_pred_h = self.encoder_value_h(value_feat).squeeze(-1)
            value_loss_h_baseline = self._encoder_value_loss(value_pred_h, batch["return_to_go"])
            gain_loss = F.relu(value_loss_raw - value_loss_h_baseline + float(encoder_surrogate_gain_margin))
            value_loss = value_loss_raw + float(encoder_surrogate_gain_coef) * gain_loss

        ib_loss = torch.tensor(0.0, device=self.device)
        ib_penalty = torch.tensor(0.0, device=self.device)
        mi_estimate = torch.tensor(0.0, device=self.device)
        effective_beta = torch.tensor(float(current_beta_ib), device=self.device)
        if self.is_mmib_algo and float(current_beta_ib) > 0.0:
            with frozen_params(self.mine):
                ib_estimate = compute_mi(self.mine, ib_feat, raw_msg)
                mi_estimate = clamp_mi_for_log(ib_estimate.detach())
                ib_penalty = self._ib_penalty(ib_estimate)
                ib_loss = effective_beta * ib_penalty

        msg_reg_loss = raw_msg.new_zeros(())
        msg_sat_ratio = (raw_msg.abs() > msg_sat_thresh).float().mean()
        msg_sat_loss = raw_msg.new_zeros(())
        encoder_loss_mean = value_loss + ib_loss + msg_reg_loss + msg_sat_loss
        if self._should_skip_update(
            encoder_loss_mean,
            value_loss,
            value_loss_h_baseline,
            gain_loss,
            ib_loss,
            ib_penalty,
            mi_estimate,
            msg_reg_loss,
            msg_sat_ratio,
            msg_sat_loss,
        ):
            self._mark_skip("encoder")
            self.opt_obs.zero_grad(set_to_none=True)
            self.opt_comm.zero_grad(set_to_none=True)
            self.opt_encoder_value.zero_grad(set_to_none=True)
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self._mark_success("encoder")

        self.opt_obs.zero_grad()
        self.opt_comm.zero_grad()
        self.opt_encoder_value.zero_grad()
        encoder_loss_mean.backward()
        encoder_params = (
            ([] if encoder_detach_obs else list(self.controller.shared_obs.parameters()))
            + list(self.controller.shared_comm.parameters())
            + list(self.encoder_value.parameters())
            + list(self.encoder_value_h.parameters())
            + list(self.encoder_value_m.parameters())
        )
        encoder_grad_norm = torch.nn.utils.clip_grad_norm_(encoder_params, max_norm=grad_norm_clip_actor)
        if not encoder_detach_obs:
            self.opt_obs.step()
        self.opt_comm.step()
        self.opt_encoder_value.step()
        return (
            float(encoder_loss_mean.item()),
            float(value_loss.item()),
            float(value_loss_raw.item()),
            float(value_loss_h_baseline.item()),
            float(gain_loss.item()),
            float(ib_loss.item()),
            float(ib_penalty.item()),
            float(mi_estimate.item()),
            float(effective_beta.item()),
            float(msg_reg_loss.item()),
            float(msg_sat_ratio.item()),
            float(msg_sat_loss.item()),
            float(encoder_grad_norm),
        )

    def _enumerate_actions(self, h_all, msg_all_b, act_all_b, comm_mat, agent_id_oh, agent_idx, state_b=None):
        batch_size_i, _, _ = h_all.shape
        q1_list = []
        q2_list = []
        eye = torch.eye(self.act_dim, device=self.device)
        chunk = int(critic_action_enum_chunk) if critic_action_enum_chunk and critic_action_enum_chunk > 0 else self.act_dim
        chunk = max(1, min(self.act_dim, chunk))
        for start in range(0, self.act_dim, chunk):
            end = min(self.act_dim, start + chunk)
            width = end - start
            act_oh_rep = eye[start:end].unsqueeze(0).expand(batch_size_i, width, self.act_dim).reshape(batch_size_i * width, self.act_dim)
            h_all_rep = h_all.repeat_interleave(width, dim=0)
            msg_all_rep = msg_all_b.repeat_interleave(width, dim=0)
            agent_id_rep = agent_id_oh.repeat_interleave(width, dim=0)
            act_all_rep = act_all_b.repeat_interleave(width, dim=0).clone()
            act_all_rep[:, agent_idx, :] = act_oh_rep
            comm_mat_rep = comm_mat.repeat_interleave(width, dim=0)
            state_rep = state_b.repeat_interleave(width, dim=0) if state_b is not None else None
            q1 = self.critic1(
                h_all_rep, msg_all_rep, act_oh_rep, agent_id_rep, act_all_rep, comm_mat_rep, state=state_rep
            ).squeeze(-1)
            q2 = self.critic2(
                h_all_rep, msg_all_rep, act_oh_rep, agent_id_rep, act_all_rep, comm_mat_rep, state=state_rep
            ).squeeze(-1)
            q1_list.append(q1.reshape(batch_size_i, width))
            q2_list.append(q2.reshape(batch_size_i, width))
        return torch.min(torch.cat(q1_list, dim=1), torch.cat(q2_list, dim=1))

    def _soft_update_critics(self):
        with torch.no_grad():
            for target_net, source_net in (
                (self.critic1_target, self.critic1),
                (self.critic2_target, self.critic2),
            ):
                for target_param, param in zip(target_net.parameters(), source_net.parameters()):
                    target_param.data.mul_(1 - target_tau).add_(param.data * target_tau)
