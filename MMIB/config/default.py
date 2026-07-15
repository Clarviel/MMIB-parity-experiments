import os
import torch

run = "train"
local_results_path = os.getenv("LOCAL_RESULTS_PATH", "./results")
exp_name = os.getenv("EXP_NAME", "")
unique_token = os.getenv("UNIQUE_TOKEN", "")
runner = os.getenv("RUNNER", "episode")
parallel_envs = int(os.getenv("PARALLEL_ENVS", 1))
train_action_mode = os.getenv("TRAIN_ACTION_MODE", "multinomial")
eval_action_mode = os.getenv("EVAL_ACTION_MODE", "greedy")
train_epsilon_start = float(os.getenv("TRAIN_EPSILON_START", 0.0))
train_epsilon_end = float(os.getenv("TRAIN_EPSILON_END", 0.0))
train_epsilon_decay_steps = int(os.getenv("TRAIN_EPSILON_DECAY_STEPS", 0))
paper_strict_mmib = os.getenv("PAPER_STRICT_MMIB", "false").lower() == "true"
parity_mode = os.getenv("MMIB_PARITY_MODE", "true").lower() == "true"
actor_use_agent_id = os.getenv("ACTOR_USE_AGENT_ID", "false").lower() == "true"
agent_type = os.getenv("AGENT_TYPE", "mlp").lower()
controller = "mmib_controller"
learner = "mmib_learner"
buffer = "episode_replay_buffer"
env_config = "simple_spread"

gamma = 0.95
lr_actor = float(os.getenv("LR_ACTOR", 1e-4 if parity_mode else 3e-4))
lr_critic = float(os.getenv("LR_CRITIC", 5e-4 if parity_mode else 3e-4))
lr_mine = 3e-4
target_tau = float(os.getenv("TARGET_TAU", 0.01 if parity_mode else 0.005))
target_update_mode = os.getenv("TARGET_UPDATE_MODE", "soft")
target_update_interval = int(os.getenv("TARGET_UPDATE_INTERVAL", 200))
grad_norm_clip_actor = float(os.getenv("GRAD_NORM_CLIP_ACTOR", 10.0))
grad_norm_clip_critic = float(os.getenv("GRAD_NORM_CLIP_CRITIC", 10.0))
grad_norm_clip_mine = float(os.getenv("GRAD_NORM_CLIP_MINE", 10.0))
critic_loss_type = os.getenv("CRITIC_LOSS_TYPE", "mse")
critic_input_mode = os.getenv("CRITIC_INPUT_MODE", "mean_field" if parity_mode else "state").lower()
critic_huber_delta = float(os.getenv("CRITIC_HUBER_DELTA", 5.0))
critic_q_reg_coef = float(os.getenv("CRITIC_Q_REG_COEF", 0.0))
critic_target_clip = float(os.getenv("CRITIC_TARGET_CLIP", 0.0))

alpha_ent = float(os.getenv("ALPHA_ENT", 0.02))
alpha_ent_end = float(os.getenv("ALPHA_ENT_END", alpha_ent))
alpha_ent_schedule = os.getenv("ALPHA_ENT_SCHEDULE", "constant")
alpha_ent_decay_steps = int(os.getenv("ALPHA_ENT_DECAY_STEPS", 0))
entropy_floor = float(os.getenv("ENTROPY_FLOOR", 0.6))
entropy_floor_end = float(os.getenv("ENTROPY_FLOOR_END", entropy_floor))
entropy_floor_schedule = os.getenv("ENTROPY_FLOOR_SCHEDULE", "constant")
entropy_floor_decay_steps = int(os.getenv("ENTROPY_FLOOR_DECAY_STEPS", 0))
entropy_floor_coef = float(os.getenv("ENTROPY_FLOOR_COEF", 0.0))
actor_detach_msg = os.getenv("ACTOR_DETACH_MSG", "false").lower() == "true"
encoder_detach_obs = os.getenv("ENCODER_DETACH_OBS", "false").lower() == "true"
actor_loss_mode = os.getenv("ACTOR_LOSS_MODE", "expected_q" if parity_mode else "policy_gradient").lower()
alpha_ib = float(os.getenv("ALPHA_IB", 1.0))
beta_ib = float(os.getenv("BETA_IB", 0.05))
beta_ib_max = float(os.getenv("BETA_IB_MAX", beta_ib))
beta_ib_late_boost_step = int(os.getenv("BETA_IB_LATE_BOOST_STEP", 0))
beta_ib_late_boost_factor = float(os.getenv("BETA_IB_LATE_BOOST_FACTOR", 1.0))
ib_penalty_mode = os.getenv("IB_PENALTY_MODE", "clamp_zero")
ib_penalty_softplus_beta = float(os.getenv("IB_PENALTY_SOFTPLUS_BETA", 5.0))
ib_sat_boost_coef = float(os.getenv("IB_SAT_BOOST_COEF", 0.0))
ib_batch_boost_threshold = float(os.getenv("IB_BATCH_BOOST_THRESHOLD", 0.1))
ib_batch_boost_multiplier = float(os.getenv("IB_BATCH_BOOST_MULTIPLIER", 1.0))
encoder_sync_sat_ratio_threshold = float(os.getenv("ENCODER_SYNC_SAT_RATIO_THRESHOLD", 1.1))
msg_reg_coef = float(os.getenv("MSG_REG_COEF", 0.05))
msg_sat_thresh = float(os.getenv("MSG_SAT_THRESH", 0.6))
msg_sat_coef = float(os.getenv("MSG_SAT_COEF", 0.0))
actor_adv_norm = os.getenv("ACTOR_ADV_NORM", "true").lower() == "true"
actor_adv_clip = float(os.getenv("ACTOR_ADV_CLIP", 5.0))
beta_ib_schedule = os.getenv("BETA_IB_SCHEDULE", "linear_warmup")
beta_ib_start = float(os.getenv("BETA_IB_START", 0.0))
beta_ib_warmup_steps = int(os.getenv("BETA_IB_WARMUP_STEPS", 5000))
use_mean_field = os.getenv("USE_MEAN_FIELD", "true").lower() == "true"
include_self_message = os.getenv("INCLUDE_SELF_MESSAGE", "true" if parity_mode else "false").lower() == "true"

hidden_dim = 128
msg_dim = int(os.getenv("MSG_DIM", 2))
comm_msg_temp = float(os.getenv("COMM_MSG_TEMP", 8.0))
comm_encoder_lr_scale = float(os.getenv("COMM_ENCODER_LR_SCALE", 0.3))
encoder_surrogate_mode = os.getenv("ENCODER_SURROGATE_MODE", "recv_hm").lower()
ib_input_mode = os.getenv("IB_INPUT_MODE", "h").lower()
encoder_value_input_mode = os.getenv("ENCODER_VALUE_INPUT_MODE", "h").lower()
encoder_surrogate_gain_coef = float(os.getenv("ENCODER_SURROGATE_GAIN_COEF", 1.0))
encoder_surrogate_gain_margin = float(os.getenv("ENCODER_SURROGATE_GAIN_MARGIN", 0.0))

num_agents = int(os.getenv("NUM_AGENTS", 5))
max_cycles = 50
comm_threshold = 0.2
comm_radius = float(os.getenv("COMM_RADIUS", comm_threshold))
comm_decay_alpha = float(os.getenv("COMM_DECAY_ALPHA", 2.0))
stochastic_topology = os.getenv("STOCHASTIC_TOPOLOGY", "false").lower() == "true"
comm_link_model = os.getenv("COMM_LINK_MODEL", "hard_threshold" if parity_mode else "distance_decay").lower()
obs_crop_message = os.getenv("OBS_CROP_MESSAGE", "false" if parity_mode else "true").lower() == "true"
simple_spread_obs_mode = os.getenv("SIMPLE_SPREAD_OBS_MODE", "full" if parity_mode else "crop_distance").lower()
partial_visible_landmarks = int(os.getenv("PARTIAL_VISIBLE_LANDMARKS", 1))
commnet_full_graph = os.getenv("COMMNET_FULL_GRAPH", "true").lower() == "true"
simple_spread_reward_mode = os.getenv(
    "SIMPLE_SPREAD_REWARD_MODE",
    "paper" if parity_mode else "global_collision",
).lower()
simple_spread_collision_coef = float(os.getenv("SIMPLE_SPREAD_COLLISION_COEF", 1.0))
simple_spread_reward_scale = float(os.getenv("SIMPLE_SPREAD_REWARD_SCALE", 1.0 if parity_mode else 0.5))

quantization_noise_std = float(os.getenv("QUANT_NOISE_STD", 0.0 if parity_mode else 0.01))
channel_noise_std = float(os.getenv("CHANNEL_NOISE_STD", 0.0 if parity_mode else 0.005))
comm_packet_drop_prob = float(os.getenv("COMM_PACKET_DROP_PROB", 0.0))

replay_capacity = 100000
batch_size = int(os.getenv("BATCH_SIZE", 256 if parity_mode else 128))
warmup_steps = int(os.getenv("WARMUP_STEPS", 5000 if parity_mode else 1000))
mine_pretrain_steps = int(os.getenv("MINE_PRETRAIN_STEPS", 1000))
train_updates_per_step = int(os.getenv("TRAIN_UPDATES_PER_STEP", 1))
train_interval_steps = int(os.getenv("TRAIN_INTERVAL_STEPS", 1))
critic_batch_mode = os.getenv("CRITIC_BATCH_MODE", "uniform")
actor_batch_mode = os.getenv("ACTOR_BATCH_MODE", "uniform")
mine_batch_mode = os.getenv("MINE_BATCH_MODE", "latest")
target_action_mode = os.getenv("TARGET_ACTION_MODE", "greedy" if parity_mode else "sample")
actor_update_interval = int(os.getenv("ACTOR_UPDATE_INTERVAL", 1))
encoder_update_interval = int(os.getenv("ENCODER_UPDATE_INTERVAL", 1))
actor_warmup_steps = int(os.getenv("ACTOR_WARMUP_STEPS", 0))
actor_skip_on_sat_recover = os.getenv("ACTOR_SKIP_ON_SAT_RECOVER", "false").lower() == "true"
critic_skip_on_sat_recover = os.getenv("CRITIC_SKIP_ON_SAT_RECOVER", "false").lower() == "true"
sat_recover_skip_critic_steps = int(os.getenv("SAT_RECOVER_SKIP_CRITIC_STEPS", 0))
late_stability_step = int(os.getenv("LATE_STABILITY_STEP", 0))
late_actor_update_interval = int(os.getenv("LATE_ACTOR_UPDATE_INTERVAL", 0))
late_encoder_update_interval = int(os.getenv("LATE_ENCODER_UPDATE_INTERVAL", 0))
late_critic_update_interval = int(os.getenv("LATE_CRITIC_UPDATE_INTERVAL", 0))
late_actor_lr_scale = float(os.getenv("LATE_ACTOR_LR_SCALE", 1.0))
late_encoder_lr_scale = float(os.getenv("LATE_ENCODER_LR_SCALE", 1.0))
late_critic_lr_scale = float(os.getenv("LATE_CRITIC_LR_SCALE", 1.0))
late_mine_lr_scale = float(os.getenv("LATE_MINE_LR_SCALE", 1.0))
skip_nonfinite_updates = os.getenv("SKIP_NONFINITE_UPDATES", "true").lower() == "true"
nonfinite_fail_fast_patience = int(os.getenv("NONFINITE_FAIL_FAST_PATIENCE", 8))
mine_update_interval = int(os.getenv("MINE_UPDATE_INTERVAL", 1))
mine_joint_updates = int(os.getenv("MINE_JOINT_UPDATES", 1))
encoder_sync_mine_updates = int(os.getenv("ENCODER_SYNC_MINE_UPDATES", 0))
mine_recover_threshold = float(os.getenv("MINE_RECOVER_THRESHOLD", 0.05))
mine_recover_updates = int(os.getenv("MINE_RECOVER_UPDATES", 0))
mine_low_estimate_threshold = float(os.getenv("MINE_LOW_ESTIMATE_THRESHOLD", 0.0))
mine_low_estimate_patience = int(os.getenv("MINE_LOW_ESTIMATE_PATIENCE", 0))
mine_recover_latest_updates = int(os.getenv("MINE_RECOVER_LATEST_UPDATES", 0))
sat_recover_ratio_threshold = float(os.getenv("SAT_RECOVER_RATIO_THRESHOLD", 1.1))
sat_recover_beta_multiplier = float(os.getenv("SAT_RECOVER_BETA_MULTIPLIER", 1.0))
sat_recover_extra_mine_updates = int(os.getenv("SAT_RECOVER_EXTRA_MINE_UPDATES", 0))
sat_recover_extra_encoder_updates = int(os.getenv("SAT_RECOVER_EXTRA_ENCODER_UPDATES", 0))
sat_recover_batch_mode = os.getenv("SAT_RECOVER_BATCH_MODE", "latest")
ib_negative_margin_coef = float(os.getenv("IB_NEGATIVE_MARGIN_COEF", 0.0))

actor_updates = 1
mine_updates = 2
max_episodes = int(os.getenv("MAX_EPISODES", 50000 if parity_mode else 30000))
log_interval = int(os.getenv("LOG_INTERVAL", 100))
learner_log_interval = int(os.getenv("LEARNER_LOG_INTERVAL", 200))
save_checkpoint_interval = int(os.getenv("SAVE_CHECKPOINT_INTERVAL", 50000))

default_algo = os.getenv("ALGO", "mmib")

try:
    _torch_has_cuda = torch.cuda.is_available()
except AssertionError:
    _torch_has_cuda = False

device = "cuda" if _torch_has_cuda else "cpu"

log_dir = os.getenv("LOG_DIR", "{local_results_path}/tb_logs/{unique_token}")
checkpoint_dir = os.getenv("CKPT_DIR", "{local_results_path}/models/{unique_token}")
checkpoint_path = os.getenv("CHECKPOINT_PATH", "")
load_step = int(os.getenv("LOAD_STEP", 0))

use_wandb = os.getenv("USE_WANDB", "false").lower() == "true"
wandb_project = os.getenv("WANDB_PROJECT", "mmib_marl")
wandb_run_name = os.getenv("WANDB_RUN_NAME", "{algo}_{env_name}_seed_{seed}")

eval_interval_steps = int(os.getenv("EVAL_INTERVAL_STEPS", 20000))
eval_before_training = os.getenv("EVAL_BEFORE_TRAINING", "false").lower() == "true"
eval_episodes = int(os.getenv("EVAL_EPISODES", 50))
eval_stochastic = os.getenv("EVAL_STOCHASTIC", "true").lower() == "true"
save_best = True
debug_phase_logs = os.getenv("DEBUG_PHASE_LOGS", "false").lower() == "true"
debug_rollout_logs = os.getenv("DEBUG_ROLLOUT_LOGS", "false").lower() == "true"
debug_rollout_interval = int(os.getenv("DEBUG_ROLLOUT_INTERVAL", 2000))
debug_env_logs = os.getenv("DEBUG_ENV_LOGS", "false").lower() == "true"
train_tb_log_interval = int(os.getenv("TRAIN_TB_LOG_INTERVAL", 100))
critic_action_enum_chunk = int(os.getenv("CRITIC_ACTION_ENUM_CHUNK", 0))

seed = int(os.getenv("SEED", 42))
