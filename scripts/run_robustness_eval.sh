#!/usr/bin/env bash
set -euo pipefail

IB_CHECKPOINT="${1:-}"
NOIB_CHECKPOINT="${2:-}"
CONDA_ENV="${CONDA_ENV:-pymarl-gpu}"

if [[ -z "$IB_CHECKPOINT" || -z "$NOIB_CHECKPOINT" ]]; then
  echo "Usage: $0 <mmib-checkpoint.pt> <noib-checkpoint.pt>" >&2
  exit 2
fi

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/results_runtime/ib_robustness"
mkdir -p "$OUT/raw" "$OUT/logs"
cd "$ROOT"

COMMON_ENV=(
  CUDA_VISIBLE_DEVICES=
  MMIB_PARITY_MODE=true
  SIMPLE_SPREAD_OBS_MODE=partial_landmark
  PARTIAL_VISIBLE_LANDMARKS=1
  OBS_CROP_MESSAGE=false
  STOCHASTIC_TOPOLOGY=false
  COMM_LINK_MODEL=hard_threshold
  COMM_RADIUS=0.6
  SIMPLE_SPREAD_REWARD_MODE=paper
  SIMPLE_SPREAD_REWARD_SCALE=1.0
  CRITIC_INPUT_MODE=mean_field
  USE_MEAN_FIELD=true
  ENCODER_SURROGATE_MODE=recv_hm
  ACTOR_DETACH_MSG=true
  ENCODER_DETACH_OBS=true
  INCLUDE_SELF_MESSAGE=true
  CHANNEL_NOISE_STD=0
  COMM_PACKET_DROP_PROB=0
)

run_eval() {
  local checkpoint="$1"
  local label="$2"
  shift 2
  env "${COMMON_ENV[@]}" "$@" \
    conda run --no-capture-output -n "$CONDA_ENV" python -u \
    MMIB/analysis/evaluate_communication_robustness.py \
    --checkpoint "$checkpoint" \
    --method-label "$label" \
    --episodes 100 \
    --seed 1000 \
    --output "$OUT/raw/${label}.json" \
    2>&1 | tee "$OUT/logs/${label}.log"
}

run_eval "$IB_CHECKPOINT" mmib_ib BETA_IB=0.01 BETA_IB_MAX=0.01
run_eval "$NOIB_CHECKPOINT" mmib_noib BETA_IB=0 BETA_IB_MAX=0 MINE_PRETRAIN_STEPS=0

MPLCONFIGDIR=/tmp/mmib-robustness-mpl \
  conda run --no-capture-output -n "$CONDA_ENV" python -u \
  scripts/summarize_robustness.py \
  --input "$OUT/raw/mmib_ib.json" \
  --input "$OUT/raw/mmib_noib.json" \
  --output-dir "$OUT"

