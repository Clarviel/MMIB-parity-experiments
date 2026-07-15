import os

paper_strict_mmib = os.getenv("PAPER_STRICT_MMIB", "false").lower() == "true"
parity_mode = os.getenv("MMIB_PARITY_MODE", "true").lower() == "true"
algo = "mmib"
controller = "mmib_controller"
learner = "mmib_learner"
buffer = "episode_replay_buffer"
train_action_mode = "multinomial"
eval_action_mode = "greedy"
train_epsilon_start = float(os.getenv("TRAIN_EPSILON_START", 0.0 if parity_mode else 0.25))
train_epsilon_end = float(os.getenv("TRAIN_EPSILON_END", 0.0 if parity_mode else 0.02))
train_epsilon_decay_steps = int(os.getenv("TRAIN_EPSILON_DECAY_STEPS", 0 if parity_mode else 200000))
actor_use_agent_id = os.getenv(
    "ACTOR_USE_AGENT_ID",
    "false" if (paper_strict_mmib or parity_mode) else "true",
).lower() == "true"
alpha_ent = float(os.getenv("ALPHA_ENT", 0.03 if parity_mode else 0.05))
alpha_ent_end = float(os.getenv("ALPHA_ENT_END", alpha_ent if parity_mode else 0.020))
alpha_ent_schedule = os.getenv("ALPHA_ENT_SCHEDULE", "constant" if parity_mode else "linear_decay")
alpha_ent_decay_steps = int(os.getenv("ALPHA_ENT_DECAY_STEPS", 0 if parity_mode else 300000))
entropy_floor = float(os.getenv("ENTROPY_FLOOR", 0.35 if parity_mode else 0.8))
entropy_floor_end = float(os.getenv("ENTROPY_FLOOR_END", entropy_floor if parity_mode else 0.45))
entropy_floor_schedule = os.getenv("ENTROPY_FLOOR_SCHEDULE", "constant" if parity_mode else "linear_decay")
entropy_floor_decay_steps = int(os.getenv("ENTROPY_FLOOR_DECAY_STEPS", 0 if parity_mode else 300000))
entropy_floor_coef = float(os.getenv("ENTROPY_FLOOR_COEF", 0.5 if parity_mode else 0.4))
actor_detach_msg = os.getenv("ACTOR_DETACH_MSG", "true" if parity_mode else "false").lower() == "true"
encoder_detach_obs = os.getenv("ENCODER_DETACH_OBS", "true" if parity_mode else "false").lower() == "true"
# Receiver-aligned surrogate is the current Simple-Spread default:
# value surrogate uses (h, recv_msg), while the IB term still compresses raw_msg.
alpha_ib = 0.12
beta_ib = float(os.getenv("BETA_IB", 0.01))
encoder_surrogate_mode = os.getenv("ENCODER_SURROGATE_MODE", "raw_hm" if paper_strict_mmib else "recv_hm").lower()
ib_input_mode = os.getenv("IB_INPUT_MODE", "obs" if paper_strict_mmib else "h").lower()
encoder_value_input_mode = os.getenv("ENCODER_VALUE_INPUT_MODE", "obs" if paper_strict_mmib else "h").lower()
critic_input_mode = os.getenv(
    "CRITIC_INPUT_MODE",
    "mean_field" if (paper_strict_mmib or parity_mode) else "state",
).lower()
# Keep beta constant, but use a weak continuous IB penalty by default so the
# MI term still provides gradient when the estimate hovers around zero.
beta_ib_max = beta_ib
beta_ib_late_boost_step = 0
beta_ib_late_boost_factor = 1.0
beta_ib_schedule = "constant"
beta_ib_start = beta_ib
beta_ib_warmup_steps = 0
ib_penalty_mode = os.getenv("IB_PENALTY_MODE", "clamp_zero" if paper_strict_mmib else "softplus")
ib_penalty_softplus_beta = float(os.getenv("IB_PENALTY_SOFTPLUS_BETA", 5.0))
ib_negative_margin_coef = 0.0
ib_sat_boost_coef = 0.0
ib_batch_boost_threshold = 1.1
ib_batch_boost_multiplier = 1.0
encoder_sync_sat_ratio_threshold = 1.1
msg_reg_coef = 0.0
msg_sat_thresh = 0.55
msg_sat_coef = 0.0
use_mean_field = os.getenv("USE_MEAN_FIELD", "true").lower() == "true"
include_self_message = os.getenv("INCLUDE_SELF_MESSAGE", "true" if parity_mode else "false").lower() == "true"
actor_loss_mode = os.getenv("ACTOR_LOSS_MODE", "expected_q" if parity_mode else "policy_gradient").lower()
mine_updates = int(os.getenv("MINE_UPDATES", 2))
mine_joint_updates = int(os.getenv("MINE_JOINT_UPDATES", 1))
mine_batch_mode = "uniform"
encoder_sync_mine_updates = 0
mine_recover_threshold = 0.75
mine_recover_updates = 0
mine_low_estimate_threshold = 0.0
mine_low_estimate_patience = 0
mine_recover_latest_updates = 0
sat_recover_ratio_threshold = 0.60
sat_recover_beta_multiplier = 1.25
sat_recover_extra_mine_updates = 0
sat_recover_extra_encoder_updates = 0
sat_recover_batch_mode = "uniform"
critic_loss_type = "huber"
critic_huber_delta = 3.0
critic_q_reg_coef = 1e-3
critic_target_clip = 400.0
lr_critic = float(os.getenv("LR_CRITIC", 5e-4 if parity_mode else 5e-5))
grad_norm_clip_critic = 5.0
# Align the learner with the replay-based actor-critic formulation in the draft:
# both critic and actor sample mini-batches from D rather than tracking only the latest rollout slice.
critic_batch_mode = "uniform"
actor_batch_mode = "uniform"
target_action_mode = os.getenv("TARGET_ACTION_MODE", "greedy" if parity_mode else "sample")
actor_adv_norm = True
actor_adv_clip = 3.0
actor_update_interval = int(os.getenv("ACTOR_UPDATE_INTERVAL", 2))
encoder_update_interval = int(os.getenv("ENCODER_UPDATE_INTERVAL", 2))
late_stability_step = int(os.getenv("LATE_STABILITY_STEP", 100000))
late_actor_update_interval = int(os.getenv("LATE_ACTOR_UPDATE_INTERVAL", 4))
late_encoder_update_interval = int(os.getenv("LATE_ENCODER_UPDATE_INTERVAL", 4))
late_critic_update_interval = int(os.getenv("LATE_CRITIC_UPDATE_INTERVAL", 1))
late_actor_lr_scale = 0.70
late_encoder_lr_scale = 0.70
late_critic_lr_scale = 0.80
late_mine_lr_scale = 0.50
skip_nonfinite_updates = True
actor_skip_on_sat_recover = False
critic_skip_on_sat_recover = False
sat_recover_skip_critic_steps = 0
target_update_mode = "soft"
target_tau = float(os.getenv("TARGET_TAU", 0.01 if parity_mode else 0.002))
eval_before_training = os.getenv("EVAL_BEFORE_TRAINING", "true").lower() == "true"

# Follow the paper-facing communication pipeline more closely:
# keep partial observability in the environment, keep IB compression on raw messages,
# and use a single downstream channel corruption instead of stacked quantization+channel noise.
quantization_noise_std = float(os.getenv("QUANT_NOISE_STD", 0.0))
channel_noise_std = float(os.getenv("CHANNEL_NOISE_STD", 0.0 if parity_mode else 0.005))
comm_packet_drop_prob = float(os.getenv("COMM_PACKET_DROP_PROB", 0.0))
