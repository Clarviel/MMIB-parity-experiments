# MMIB Parity Experiments

This repository contains a cleaned, reproducible release of the current MMIB
multi-agent communication experiments. It includes the three core methods,
the two principal ablations, plotting/evaluation utilities, and the processed
data and figures used in the current Simple-Spread analysis.

## Included methods

| Run name | Description |
|---|---|
| `mmib` | Receiver-aligned MMIB with `Z=(h, recv_msg)` and `beta_ib=0.01` |
| `commnet` | CommNet communication baseline |
| `indep` | Independent-agent baseline without communication |
| `mmib_noib` | MMIB architecture with the IB/MINE objective disabled |
| `mmib_no_meanfield` | MMIB with mean-field critic inputs disabled |

The main experiment uses partial landmark observation, deterministic
hard-threshold communication, and the shared paper-style Simple-Spread reward.
The exact environment variables are encoded in `scripts/run_experiment.sh`.

## Repository layout

```text
MMIB/                         training, evaluation, and environment code
scripts/run_experiment.sh     common launcher for all methods and ablations
scripts/run_robustness_eval.sh
scripts/plot_partial_v1_ieee_curves.py
scripts/summarize_robustness.py
results/partial_v1_seed42/    training/evaluation data and comparison figures
results/ib_robustness_seed42/ evaluation-only IB robustness study
```

Model checkpoints and TensorBoard event files are intentionally excluded from
Git because they are large generated artifacts. They can be recreated using
the provided launch scripts.

## Installation

Python 3.10 is recommended. The recorded experiments used PyTorch 2.10 with
CUDA 12.8, but the code also supports CPU execution.

```bash
conda create -n mmib-public python=3.10 -y
conda activate mmib-public
python -m pip install -r requirements.txt
```

For a CUDA build, install the appropriate PyTorch wheel for the host before
installing the remaining requirements.

The repository retains the optional quadruped MuJoCo environment code, but the
published result snapshot is for Simple-Spread. Install `mujoco` separately if
you want to use `--env-config quadruped_mujoco`.

## Run the main comparison

All commands are run from the repository root. The default run length is
16,000 episodes, corresponding to approximately 800k Simple-Spread environment
steps with a 50-step horizon.

```bash
bash scripts/run_experiment.sh mmib 42
bash scripts/run_experiment.sh commnet 42
bash scripts/run_experiment.sh indep 42
```

Use the optional third argument for a short smoke test:

```bash
bash scripts/run_experiment.sh mmib 42 20
```

If the Conda environment has another name, set `CONDA_ENV`:

```bash
CONDA_ENV=pymarl-gpu bash scripts/run_experiment.sh mmib 42
```

## Run the ablations

```bash
bash scripts/run_experiment.sh mmib_noib 42
bash scripts/run_experiment.sh mmib_no_meanfield 42
```

Outputs are written to `results_runtime/` and console logs to `run_logs/`.
These generated directories are ignored by Git.

## Evaluate communication robustness

After training the MMIB and no-IB runs to the same step:

```bash
bash scripts/run_robustness_eval.sh \
  results_runtime/models/partial_v1_mmib__seed_42/800000/model.pt \
  results_runtime/models/partial_v1_mmib_noib__seed_42/800000/model.pt
```

The evaluator compares greedy and stochastic policies under channel noise and
inter-agent packet loss, then writes raw JSON, validated CSV summaries, and
PDF/PNG plots.

## Reproduce the figures

The published training logs are retained under
`results/partial_v1_seed42/logs/` so the figures can be regenerated:

```bash
MPLCONFIGDIR=/tmp/mmib-mpl python scripts/plot_partial_v1_ieee_curves.py
```

To regenerate the robustness summaries from the included raw JSON:

```bash
python scripts/summarize_robustness.py \
  --input results/ib_robustness_seed42/raw/mmib_ib_seed42_step800k.json \
  --input results/ib_robustness_seed42/raw/mmib_noib_seed42_step800k.json \
  --output-dir results/ib_robustness_seed42
```

## Current evidence and limitations

The seed-42 partial-observation comparison shows a clear preliminary MMIB
advantage over CommNet and Independent in the main reward curves. This is not
yet a final statistical claim; multi-seed mean and confidence intervals are
still required.

The included seed-42 IB robustness study is also preliminary. It did **not**
show a reliable robustness advantage for IB over no-IB and indicates weak
dependence on neighbor messages at the evaluated checkpoint. See
`results/ib_robustness_seed42/summary/summary.md` for the exact numbers and
caveats.

## License and attribution

The release is provided under the Apache License 2.0. The implementation is
built on PyMARL-style CTDE infrastructure and uses PettingZoo MPE for
Simple-Spread. Third-party packages remain subject to their own licenses.
