# Partial-observation Simple-Spread, seed 42

This snapshot contains the training and evaluation records for the current
communication-needed Simple-Spread configuration. Every agent observes one
landmark, and communication uses a deterministic hard-threshold graph.

## Configuration

```text
num_agents=5
max_cycles=50
SIMPLE_SPREAD_OBS_MODE=partial_landmark
PARTIAL_VISIBLE_LANDMARKS=1
SIMPLE_SPREAD_REWARD_MODE=paper
SIMPLE_SPREAD_REWARD_SCALE=1.0
COMM_LINK_MODEL=hard_threshold
STOCHASTIC_TOPOLOGY=false
COMM_RADIUS=0.6
ENCODER_SURROGATE_MODE=recv_hm
CRITIC_INPUT_MODE=mean_field
BETA_IB=0.01 (MMIB only)
EVAL_INTERVAL_STEPS=20000
EVAL_EPISODES=50
```

## Results through 800k steps

| Method | Greedy at 800k | Stochastic at 800k | Best greedy | Best step | Mean greedy, 300k-800k |
|---|---:|---:|---:|---:|---:|
| MMIB | -114.737 | -121.285 | -110.122 | 320k | -116.706 |
| MMIB without IB | -115.492 | -114.368 | -105.590 | 560k | -116.116 |
| MMIB without mean field | -113.991 | -118.109 | -107.537 | 620k | -121.532 |
| CommNet | -145.967 | -146.200 | -130.286 | 700k | -146.213 |
| Independent | -135.055 | -134.504 | -127.894 | 780k | -141.708 |

Higher reward is better.

The core MMIB model clearly outperforms CommNet and Independent in this seed.
However, the no-IB model is competitive with MMIB, so this single-seed training
comparison does not establish that the IB objective is necessary. The no-mean-
field model has a similar endpoint but a weaker post-300k average, which should
be checked with matched multi-seed runs before drawing a mechanism conclusion.

## Files

- `all_methods_eval_data.csv`: all available eval nodes for the five variants.
- `partial_v1_eval_data.csv`: original three-method eval export.
- `partial_v1_train_data.csv`: original three-method training export.
- `logs/`: sanitized raw console logs used to regenerate the exports and plots.
- `plots/ieee/`: PDF/PNG comparison figures and summary statistics.

