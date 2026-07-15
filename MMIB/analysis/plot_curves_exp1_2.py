# plot_curves.py
# Paper-style TensorBoard curve plotter:
# - Combined eval curves for multiple runs
# - Show ALL eval points with markers (e.g., 30 points for 30k/1k)
# - Optional rolling-mean smoothing for the line (still show raw points)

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


def _pretty_name_from_logdir(log_dir: Path) -> str:
    name = log_dir.name
    # common: "{algo}_msg{d}"
    parts = name.split("_")
    if parts:
        return parts[0].lower()
    return name.lower()


def _rolling_mean(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(y) < 2:
        return y
    window = min(window, len(y))
    kernel = np.ones(window, dtype=np.float64) / window
    # pad to keep length
    y_pad = np.pad(y, (window - 1, 0), mode="edge")
    sm = np.convolve(y_pad, kernel, mode="valid")
    return sm


def plot_eval_all(
    out_path: Path,
    series: Dict[str, Tuple[List[int], List[float]]],
    smooth_window: int = 7,     # 比 3 更平滑
    interp_points: int = 600,   # 插值后的曲线密度
    dpi: int = 220,
):
    plt.figure(figsize=(7.2, 4.6))
    ax = plt.gca()

    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Reward", fontsize=12)
    ax.grid(True, alpha=0.25, linewidth=0.8)

    order = ["commnet", "mmib", "indep"]
    pretty = {
        "mmib": "MMIB",
        "commnet": "Commnet",
        "indep": "Independent Learning",
    }

    palette = {
        "mmib": "#D55E00",      # vibrant orange
        "commnet": "#0072B2",   # deep blue
        "indep": "#009E73",     # teal/green
    }

    for algo in order:
        if algo not in series:
            continue
        steps, vals = series[algo]
        if not steps:
            continue

        x = np.asarray(steps, dtype=np.float64)
        y = np.asarray(vals, dtype=np.float64)

        # sort by x (保险)
        idx = np.argsort(x)
        x, y = x[idx], y[idx]

        # 1) rolling mean smoothing (same length)
        y_smooth = _rolling_mean(y, smooth_window)

        # 2) interpolate to make curve visually smooth
        if len(x) >= 2 and interp_points > len(x):
            x_dense = np.linspace(x.min(), x.max(), interp_points)
            y_dense = np.interp(x_dense, x, y_smooth)  # piecewise-linear but smooth-looking
        else:
            x_dense, y_dense = x, y_smooth

        # smooth curve line
        ax.plot(
            x_dense, y_dense,
            linewidth=2.2,
            label=pretty.get(algo, algo.upper()),
            color=palette.get(algo, None),
        )

        # IMPORTANT: markers use y_smooth (so markers sit ON the curve)
        ax.plot(
            x, y_smooth,
            linestyle="None",
            marker="o",
            markersize=4.2,
            color=palette.get(algo, None),
            markeredgecolor="white",
            markeredgewidth=0.4,
        )

    # Place legend inside,靠右上方，减少遮挡曲线
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.07), frameon=True, fontsize=9)

    plt.tight_layout(rect=[0.0, 0.06, 1.0, 1.0])
    plt.gcf().text(
        0.5, 0.015,
        "Fig. 1. Average reward of different algorithms",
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
    parser.add_argument("--smooth", type=int, default=3,
                        help="Rolling mean window on eval curve line (raw points still shown).")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    out_path = resolve_output_path(args.out)

    eval_series: Dict[str, Tuple[List[int], List[float]]] = {}
    for d in args.log_dirs:
        log_dir = Path(d)
        algo = _pretty_name_from_logdir(log_dir)

        steps, vals = load_scalar_series(log_dir, args.eval_tag)
        if steps is None:
            print(f"[WARN] {algo}: no eval tag found in {log_dir}")
            continue

        # Debug: how many eval points we got
        print(f"[INFO] {algo}: eval points = {len(steps)}, "
              f"steps range = [{steps[0]}..{steps[-1]}], unique steps = {len(set(steps))}")

        eval_series[algo] = (steps, vals)

    if not eval_series:
        print("[ERR] No eval data found. Check log dirs and eval tag.")
        return

    plot_eval_all(out_path, eval_series, smooth_window=args.smooth, dpi=args.dpi)


if __name__ == "__main__":
    main()
