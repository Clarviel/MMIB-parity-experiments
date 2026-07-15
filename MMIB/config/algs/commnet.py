import os

algo = "commnet"
controller = "mmib_controller"
learner = "mmib_learner"
buffer = "episode_replay_buffer"
train_action_mode = "multinomial"
eval_action_mode = "greedy"
beta_ib = 0.0
use_mean_field = False
mine_updates = 0
# CommNet should expose global communication information by default.
# Keep an env override for ablations, but default to a full graph.
commnet_full_graph = os.getenv("COMMNET_FULL_GRAPH", "true").lower() == "true"
