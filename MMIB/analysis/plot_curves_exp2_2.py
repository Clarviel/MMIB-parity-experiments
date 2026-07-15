# plot_curves.py
# Paper-style TensorBoard curve plotter for IB ablation:
# - Input: multiple run dirs (e.g., runs/exp1_2/ib_on/r02 ...)
# - Group by parent folder name: ib_on / ib_off
# - For each group: mean curve across seeds + optional std band
# - Show ALL eval points with markers (points are mean at each eval step)
# - Smooth ONLY the plotted line (mean curve), markers remain on mean points

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from MMIB.analysis.plot_utils import resolve_output_path
from MMIB.analysis.tb_utils import load_scalar_series


def _group_name_from_logdir(log_dir: Path) -> str:
    # runs/exp1_2/ib_on/r02  -> ib_on
    # runs/exp1_2/ib_off/r05 -> ib_off
    return log_dir.parent.name.lower()


def _rolling_mean_centered(y: np.ndarray, window: int) -> np.ndarray:
    """
    Centered rolling mean to avoid phase shift.
    Keeps length unchanged.
    """
    if window <= 1 or len(y) < 3:
        return y
    window = min(window, len(y))
    if window % 2 == 0:
        window += 1  # force odd for centered
        if window > len(y):
            window = len(y) if len(y) % 2 == 1 else len(y) - 1
            window = max(window, 1)

    pad = window // 2
    y_pad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / window
    sm = np.convolve(y_pad, kernel, mode="valid")
    return sm


def _resolve_out_path(out_arg: str) -> Path:
    return resolve_output_path(out_arg)


def _align_by_steps(
    curves: List[Tuple[List[int], List[float]]],
    align_mode: str = "intersection",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    curves: list of (steps, vals) for each seed

    Returns:
      x_steps: [T]
      y_mean:  [T]
      y_std:   [T]

    align_mode:
      - "intersection": only keep steps that appear in ALL seeds (recommended)
      - "minlen": align by last min length (assumes identical eval schedule)
    """
    if not curves:
        return np.array([]), np.array([]), np.array([])

    if align_mode == "minlen":
        min_len = min(len(v) for _, v in curves)
        xs = np.asarray(curves[0][0][-min_len:], dtype=np.float64)
        Y = np.stack([np.asarray(v[-min_len:], dtype=np.float64) for _, v in curves], axis=0)
        return xs, Y.mean(axis=0), Y.std(axis=0)

    # intersection by step value
    step_sets = [set(s) for s, _ in curves]
    common = set.intersection(*step_sets)
    if not common:
        # fallback to minlen
        return _align_by_steps(curves, align_mode="minlen")

    x_steps = np.array(sorted(common), dtype=np.float64)

    Ys = []
    for steps, vals in curves:
        m = {int(s): float(v) for s, v in zip(steps, vals)}
        Ys.append(np.array([m[int(s)] for s in x_steps], dtype=np.float64))
    Y = np.stack(Ys, axis=0)
    return x_steps, Y.mean(axis=0), Y.std(axis=0)


def plot_eval_all(
    out_path: Path,
    grouped_series: Dict[str, List[Tuple[List[int], List[float]]]],
    smooth_window: int = 5,
    interp_points: int = 600,
    dpi: int = 220,
    show_std: bool = True,
    align_mode: str = "intersection",  # intersection is safest
):
    plt.figure(figsize=(7.2, 4.6))
    ax = plt.gca()

    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Reward", fontsize=12)
    ax.grid(True, alpha=0.25, linewidth=0.8)

    # Only two curves for your ablation
    order = ["ib_on", "ib_off"]
    pretty = {
        "ib_on": "MMIB (with IB)",
        "ib_off": "MMIB (w/o IB)",
    }
    palette = {
        "ib_on": "#D55E00",   # orange
        "ib_off": "#0072B2",  # blue
    }

    for g in order:
        if g not in grouped_series:
            continue
        curves = grouped_series[g]
        if not curves:
            continue

        x, y_mean, y_std = _align_by_steps(curves, align_mode=align_mode)
        if len(x) == 0:
            continue

        # smooth mean for line only (avoid points outside curve)
        y_line = _rolling_mean_centered(y_mean, smooth_window)

        # interpolate line
        if len(x) >= 2 and interp_points > len(x):
            x_dense = np.linspace(x.min(), x.max(), interp_points)
            y_dense = np.interp(x_dense, x, y_line)
        else:
            x_dense, y_dense = x, y_line

        ax.plot(
            x_dense, y_dense,
            linewidth=2.4,
            label=pretty.get(g, g),
            color=palette.get(g, None),
        )

        # markers: mean points (true 30 eval points)
        ax.scatter(
            x, y_mean,
            s=34,
            color=palette.get(g, None),
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )

        # std band on raw mean (not smoothed)
        if show_std and len(curves) >= 2:
            ax.fill_between(
                x,
                y_mean - y_std,
                y_mean + y_std,
                color=palette.get(g, None),
                alpha=0.18,
                linewidth=0.0,
                zorder=1,
            )

        print(f"[INFO] {g}: seeds={len(curves)} | aligned points={len(x)} "
              f"| step range=[{int(x[0])}..{int(x[-1])}]")

    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.07), frameon=True, fontsize=9)

    plt.tight_layout(rect=[0.0, 0.06, 1.0, 1.0])
    plt.gcf().text(
        0.5, 0.015,
        "Fig. 1. IB ablation on Simple-Spread (mean across seeds, markers are eval points)",
        ha="center", va="bottom", fontsize=11
    )

    plt.savefig(out_path, dpi=dpi)
    plt.close()
    print(f"[OK] saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dirs", nargs="+", required=True)
    parser.add_argument("--out", type=str, required=True,
                        help="Output file path (e.g., runs/xxx/plot.png) OR output dir.")
    parser.add_argument("--eval-tag", type=str, default="eval/avg_reward")
    parser.add_argument("--smooth", type=int, default=5,
                        help="Centered rolling mean window for the MEAN curve line.")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--no-std", action="store_true", help="Disable std band.")
    parser.add_argument("--align", type=str, default="intersection",
                        choices=["intersection", "minlen"],
                        help="How to align multiple seeds (recommended: intersection).")
    args = parser.parse_args()

    out_path = _resolve_out_path(args.out)

    grouped: Dict[str, List[Tuple[List[int], List[float]]]] = {}

    for d in args.log_dirs:
        log_dir = Path(d)
        group = _group_name_from_logdir(log_dir)

        steps, vals = load_scalar_series(log_dir, args.eval_tag)
        if steps is None:
            print(f"[WARN] {group}: no eval tag found in {log_dir}")
            continue

        print(f"[INFO] {group}/{log_dir.name}: eval points={len(steps)}, "
              f"range=[{steps[0]}..{steps[-1]}]")

        grouped.setdefault(group, []).append((steps, vals))

    if not grouped:
        print("[ERR] No eval data found. Check log dirs and eval tag.")
        return

    plot_eval_all(
        out_path,
        grouped_series=grouped,
        smooth_window=args.smooth,
        dpi=args.dpi,
        show_std=(not args.no_std),
        align_mode=args.align,
    )


if __name__ == "__main__":
    main()
