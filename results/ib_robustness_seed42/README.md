# Partial-v1 IB robustness evaluation

This directory records a low-cost, evaluation-only comparison between the
seed-42 MMIB and MMIB-without-IB checkpoints at exactly 800k environment
steps. No policy parameters are updated.

## Scope

- Checkpoints: `partial_v1_mmib__seed_42/800000` and
  `partial_v1_mmib_noib__seed_42/800000`
- Environment seeds: 1000-1099
- Evaluation episodes: 100 per condition and action mode
- Action modes: greedy and stochastic
- Channel noise standard deviations: 0, 0.02, 0.05, 0.10, 0.20
- Inter-agent packet drop probabilities: 0, 0.10, 0.30, 0.50, 1.00
- Packet loss does not remove the local self message
- Evaluation runs on CPU so the active seed-43/44 GPU training jobs are not
  disturbed

## Layout

- `raw/`: per-episode JSON records and checkpoint/config metadata
- `summary/`: validated CSV tables, paired effects, and validation report
- `plots/`: PDF and PNG robustness figures
- `raw/`: sanitized per-episode evaluator output

## Reproduce

After recreating the two 800k checkpoints, run from the repository root:

```bash
bash scripts/run_robustness_eval.sh <mmib-checkpoint.pt> <noib-checkpoint.pt>
```

Checkpoints are not committed because they are large generated artifacts.

This seed-42 experiment is a preliminary mechanism check. It is not sufficient
for a multi-seed publication claim; seed-43/44 paired no-IB evaluations remain
planned after the current background training reaches 800k.

## Completed seed-42 finding

The evaluation completed successfully with 3,600 episodes and passed the data
coverage, seed-alignment, and finite-value checks in `summary/validation.json`.

- Greedy baseline reward was -115.750 for MMIB and -115.119 without IB. The
  paired difference, IB minus no-IB, was -0.631 +/- 4.176 (95% CI).
- At channel noise 0.20, the paired change from each method's own baseline was
  +0.045 +/- 0.241 for MMIB and +0.133 +/- 0.546 without IB.
- At 100% inter-agent packet loss, the paired change was -0.012 +/- 0.026 for
  MMIB and +0.094 +/- 0.348 without IB.
- Stochastic evaluation also did not show an IB robustness advantage; the IB
  checkpoint was lower than no-IB under every tested condition.

For seed 42, neither model materially depends on neighbor messages at 800k.
This result does not support an IB robustness advantage and instead indicates
that the current policy relies mainly on local hidden/self-message information.
The conclusion must be checked again with paired seed-43/44 checkpoints.
