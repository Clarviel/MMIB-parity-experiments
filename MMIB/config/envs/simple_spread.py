import os

paper_strict_mmib = os.getenv("PAPER_STRICT_MMIB", "false").lower() == "true"
parity_mode = os.getenv("MMIB_PARITY_MODE", "true").lower() == "true"
env_name = "simple_spread"
runner = os.getenv("RUNNER", "episode" if (paper_strict_mmib or parity_mode) else "parallel")
parallel_envs = int(os.getenv("PARALLEL_ENVS", 1 if (paper_strict_mmib or parity_mode) else 4))
num_agents = int(os.getenv("NUM_AGENTS", 5))
max_cycles = int(os.getenv("MAX_CYCLES", 50))
comm_threshold = float(os.getenv("COMM_THRESHOLD", 0.2))
comm_radius = float(os.getenv("COMM_RADIUS", comm_threshold))
comm_decay_alpha = float(os.getenv("COMM_DECAY_ALPHA", 2.0))
stochastic_topology = os.getenv(
    "STOCHASTIC_TOPOLOGY",
    "false" if (paper_strict_mmib or parity_mode) else "true",
).lower() == "true"
comm_link_model = os.getenv(
    "COMM_LINK_MODEL",
    "hard_threshold" if (paper_strict_mmib or parity_mode) else "distance_decay",
).lower()
# Parity mode intentionally keeps the stronger PettingZoo observation first.
# After this learns stably, turn OBS_CROP_MESSAGE=true back on as a separate ablation.
obs_crop_message = os.getenv("OBS_CROP_MESSAGE", "false" if parity_mode else "true").lower() == "true"
simple_spread_obs_mode = os.getenv(
    "SIMPLE_SPREAD_OBS_MODE",
    "full" if parity_mode else "crop_distance",
).lower()
partial_visible_landmarks = int(os.getenv("PARTIAL_VISIBLE_LANDMARKS", 1))
simple_spread_reward_scale = float(
    os.getenv("SIMPLE_SPREAD_REWARD_SCALE", 1.0 if (paper_strict_mmib or parity_mode) else 0.5)
)
simple_spread_reward_mode = os.getenv(
    "SIMPLE_SPREAD_REWARD_MODE",
    "paper" if parity_mode else "global_collision",
).lower()
