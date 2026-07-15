#!/usr/bin/env bash
set -euo pipefail

METHOD="${1:-}"
SEED="${2:-42}"
MAX_EPISODES="${3:-16000}"
CONDA_ENV="${CONDA_ENV:-pymarl-gpu}"

if [[ -z "$METHOD" ]]; then
  echo "Usage: $0 {mmib|commnet|indep|mmib_noib|mmib_no_meanfield} [seed] [max_episodes]" >&2
  exit 2
fi

case "$METHOD" in
  mmib)
    ALGO=mmib
    RUN_NAME=partial_v1_mmib
    ;;
  commnet)
    ALGO=commnet
    RUN_NAME=partial_v1_commnet
    ;;
  indep)
    ALGO=indep
    RUN_NAME=partial_v1_indep
    ;;
  mmib_noib)
    ALGO=mmib
    RUN_NAME=partial_v1_mmib_noib
    ;;
  mmib_no_meanfield)
    ALGO=mmib
    RUN_NAME=partial_v1_mmib_no_meanfield
    ;;
  *)
    echo "Unknown method: $METHOD" >&2
    exit 2
    ;;
esac

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TOKEN="${RUN_NAME}__seed_${SEED}"
mkdir -p "$ROOT/run_logs" "$ROOT/results_runtime"
cd "$ROOT"

export MMIB_PARITY_MODE=true
export RUNNER=episode
export PARALLEL_ENVS=1
export SIMPLE_SPREAD_OBS_MODE=partial_landmark
export PARTIAL_VISIBLE_LANDMARKS=1
export OBS_CROP_MESSAGE=false
export STOCHASTIC_TOPOLOGY=false
export COMM_LINK_MODEL=hard_threshold
export COMM_RADIUS=0.6
export SIMPLE_SPREAD_REWARD_MODE=paper
export SIMPLE_SPREAD_REWARD_SCALE=1.0
export CRITIC_INPUT_MODE=mean_field
export USE_MEAN_FIELD=true
export ENCODER_SURROGATE_MODE=recv_hm
export ACTOR_DETACH_MSG=true
export ENCODER_DETACH_OBS=true
export INCLUDE_SELF_MESSAGE=true
export QUANT_NOISE_STD=0
export CHANNEL_NOISE_STD=0
export COMM_PACKET_DROP_PROB=0
export BETA_IB=0.01
export BETA_IB_MAX=0.01
export EVAL_INTERVAL_STEPS=20000
export EVAL_EPISODES=50
export EVAL_STOCHASTIC=true
export MAX_EPISODES
export SEED
export EXP_NAME="$RUN_NAME"
export UNIQUE_TOKEN="$TOKEN"
export LOCAL_RESULTS_PATH="$ROOT/results_runtime"

if [[ "$METHOD" == "mmib_noib" ]]; then
  export BETA_IB=0
  export BETA_IB_MAX=0
  export MINE_PRETRAIN_STEPS=0
  export MINE_UPDATES=0
  export MINE_JOINT_UPDATES=0
fi

if [[ "$METHOD" == "mmib_no_meanfield" ]]; then
  export USE_MEAN_FIELD=false
fi

RUN=(python -u MMIB/main.py
  --group run
  --entry train
  --algo "$ALGO"
  --env-config simple_spread
  --exp-name "$RUN_NAME"
  --unique-token "$TOKEN")

if command -v conda >/dev/null 2>&1; then
  conda run --no-capture-output -n "$CONDA_ENV" "${RUN[@]}" \
    2>&1 | tee "$ROOT/run_logs/${TOKEN}.log"
else
  "${RUN[@]}" 2>&1 | tee "$ROOT/run_logs/${TOKEN}.log"
fi

