# plot_curves.py
# Read TensorBoard event files and plot:
#  1) one training curve per method (train/episode_reward)
#  2) one combined evaluation plot for all methods (eval/avg_reward)
#
# Usage:
#   python plot_curves.py --log-dirs runs/noise10k/mmib_msg2 runs/noise10k/commnet_msg2 runs/noise10k/indep_msg2 --out runs/noise10k/plots
#
# Notes:
# - Assumes your Logger writes:
#     train/episode_reward  (step=episode)
#     eval/avg_reward       (step=episode)
# - Works even if there are multiple event files; it merges scalars across them by step.

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from MMIB.analysis.plot_utils import ensure_output_dir
from MMIB.analysis.tb_utils import load_scalar_series


def _pretty_name_from_logdir(log_dir: Path) -> str:
    # e.g. runs/noise10k/mmib_msg2 -> mmib
    name = log_dir.name
    # common pattern: "{algo}_msg{d}"
    parts = name.split("_")
    if parts:
        return parts[0].lower()
    return name.lower()


def _save_train_plot(out_dir: Path, algo: str, steps: List[int], vals: List[float]):
    plt.figure(figsize=(8, 5))
    plt.plot(steps, vals, label=f"{algo} train")
    plt.xlabel("Episode")
    plt.ylabel("Train episode reward")
    plt.title(f"Training Curve: {algo}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = out_dir / f"train_{algo}.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[OK] saved {out_path}")


def _save_eval_combined_plot(
    out_dir: Path, series: Dict[str, Tuple[List[int], List[float]]]
):
    plt.figure(figsize=(8, 5))
    any_plotted = False

    for algo, (steps, vals) in series.items():
        if steps is None or vals is None or len(steps) == 0:
            continue
        plt.plot(steps, vals, label=algo)
        any_plotted = True

    plt.xlabel("Episode")
    plt.ylabel("Eval avg reward")
    plt.title("Evaluation Curves (All Methods)")
    if any_plotted:
        plt.legend()
    else:
        plt.text(0.5, 0.5, "No eval data found", ha="center", va="center")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = out_dir / "eval_all.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[OK] saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log-dirs",
        nargs="+",
        required=True,
        help="List of run directories containing TensorBoard event files.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="plots",
        help="Output directory for saved plots.",
    )
    parser.add_argument(
        "--train-tag",
        type=str,
        default="train/episode_reward",
        help="TensorBoard tag for training curve.",
    )
    parser.add_argument(
        "--eval-tag",
        type=str,
        default="eval/avg_reward",
        help="TensorBoard tag for evaluation curve.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    ensure_output_dir(out_dir)

    eval_series: Dict[str, Tuple[List[int], List[float]]] = {}

    for d in args.log_dirs:
        log_dir = Path(d)
        algo = _pretty_name_from_logdir(log_dir)

        # Train curve (individual)
        tr_steps, tr_vals = load_scalar_series(log_dir, args.train_tag)
        if tr_steps is None:
            print(f"[WARN] {algo}: no train tag '{args.train_tag}' found in {log_dir}")
        else:
            _save_train_plot(out_dir, algo, tr_steps, tr_vals)

        # Eval curve (for combined)
        ev_steps, ev_vals = load_scalar_series(log_dir, args.eval_tag)
        if ev_steps is None:
            print(f"[WARN] {algo}: no eval tag '{args.eval_tag}' found in {log_dir}")
        else:
            eval_series[algo] = (ev_steps, ev_vals)

    _save_eval_combined_plot(out_dir, eval_series)

    print("\nDone.")
    print(f"- Individual train plots: {out_dir}/train_<algo>.png")
    print(f"- Combined eval plot:     {out_dir}/eval_all.png")


if __name__ == "__main__":
    main()
