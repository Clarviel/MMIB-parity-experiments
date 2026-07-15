# MMIB package

This directory contains the implementation used by the public parity
experiments. See the repository-level `README.md` and
`scripts/run_experiment.sh` for the supported, fully specified commands.

The command-line entry point is:

```bash
python -u MMIB/main.py --group run --entry train \
  --algo <mmib|commnet|indep> --env-config simple_spread
```

The current public comparison includes:

- receiver-aligned MMIB with `ENCODER_SURROGATE_MODE=recv_hm`;
- CommNet and Independent baselines;
- no-IB (`BETA_IB=0`, MINE updates disabled);
- no-mean-field (`USE_MEAN_FIELD=false`).

Use the repository scripts rather than invoking this entry point directly when
reproducing reported results, because the scripts also pin the environment,
communication graph, reward, evaluation interval, and ablation flags.

