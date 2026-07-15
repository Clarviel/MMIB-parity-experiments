# Partial-v1 IB robustness summary

This is a seed-42 checkpoint evaluation, not a multi-seed final claim. Rewards are means over 100 episodes with common environment seeds 1000-1099.

Validation status: **passed**.

## Greedy

| Condition | MMIB (IB) | MMIB (w/o IB) | IB - w/o IB |
|---|---:|---:|---:|
| baseline | -115.750 | -115.119 | -0.631 +/- 4.176 |
| noise_002 | -115.727 | -115.116 | -0.611 +/- 4.174 |
| noise_005 | -115.733 | -115.088 | -0.646 +/- 4.178 |
| noise_010 | -115.753 | -115.142 | -0.611 +/- 4.070 |
| noise_020 | -115.705 | -114.987 | -0.718 +/- 4.035 |
| drop_010 | -115.750 | -115.110 | -0.640 +/- 4.178 |
| drop_030 | -115.750 | -115.101 | -0.649 +/- 4.179 |
| drop_050 | -115.763 | -115.254 | -0.509 +/- 4.190 |
| drop_100 | -115.762 | -115.025 | -0.737 +/- 4.203 |

## Stochastic

| Condition | MMIB (IB) | MMIB (w/o IB) | IB - w/o IB |
|---|---:|---:|---:|
| baseline | -117.742 | -111.900 | -5.842 +/- 3.686 |
| noise_002 | -117.468 | -112.967 | -4.501 +/- 4.188 |
| noise_005 | -117.517 | -112.984 | -4.533 +/- 4.195 |
| noise_010 | -117.591 | -113.028 | -4.563 +/- 4.206 |
| noise_020 | -117.616 | -113.074 | -4.541 +/- 4.196 |
| drop_010 | -118.015 | -113.370 | -4.645 +/- 3.933 |
| drop_030 | -118.026 | -113.450 | -4.576 +/- 3.944 |
| drop_050 | -118.026 | -113.386 | -4.640 +/- 3.928 |
| drop_100 | -118.026 | -113.454 | -4.572 +/- 3.949 |

## Caveats

- Both methods transmit the same two-dimensional float message, so this evaluates robustness, not physical bit-rate reduction.
- Packet loss applies only to inter-agent links; the local self message is preserved.
- A multi-seed conclusion requires the planned seed-43 and seed-44 paired ablations.
