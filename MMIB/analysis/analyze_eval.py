import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from MMIB.analysis.tb_utils import load_scalar_series


def final_score_from_series(
    steps: List[int], vals: List[float], last_k: int = 5
) -> float:
    if len(vals) == 0:
        return float("nan")
    k = min(last_k, len(vals))
    return float(np.mean(vals[-k:]))


# ----------------------------
# Parse algo name from directory name
# ----------------------------
def infer_algo_name(dir_name: str, algo_regex: str) -> Optional[str]:
    """
    Default: look for mmib|commnet|indep in folder name.
    You can override with --algo-regex.
    """
    m = re.search(algo_regex, dir_name, flags=re.IGNORECASE)
    if not m:
        return None
    return m.group(0).lower()


# ----------------------------
# Stats: Welch t-test (fallback if scipy not installed)
# ----------------------------
def welch_ttest_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    """
    Welch's t-test p-value (two-sided).
    Tries SciPy first; falls back to a normal-approx if SciPy missing.
    """
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")

    try:
        from scipy.stats import ttest_ind
        _, p = ttest_ind(a, b, equal_var=False)
        return float(p)
    except Exception:
        # Fallback: approximate with normal distribution (rough).
        # This is NOT as accurate as SciPy's t distribution, but gives a signal.
        ma, mb = a.mean(), b.mean()
        va, vb = a.var(ddof=1), b.var(ddof=1)
        na, nb = len(a), len(b)
        se = np.sqrt(va/na + vb/nb)
        if se <= 0:
            return float("nan")
        t = (ma - mb) / se
        # two-sided normal approx
        from math import erf, sqrt
        p = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(t)/sqrt(2.0))))
        return float(p)


# ----------------------------
# Plot helpers
# ----------------------------
def plot_bar_mean_std(scores_by_algo: Dict[str, np.ndarray], out_path: Path) -> None:
    algos = list(scores_by_algo.keys())
    means = [np.nanmean(scores_by_algo[a]) for a in algos]
    stds = [np.nanstd(scores_by_algo[a]) for a in algos]

    plt.figure(figsize=(6, 4))
    plt.bar(algos, means, yerr=stds, capsize=6)
    plt.ylabel("Final Eval Score (mean of last K evals)")
    plt.title("Algorithm Comparison (Mean ± Std)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_box(scores_by_algo: Dict[str, np.ndarray], out_path: Path) -> None:
    algos = list(scores_by_algo.keys())
    data = [scores_by_algo[a][~np.isnan(scores_by_algo[a])] for a in algos]

    plt.figure(figsize=(6, 4))
    plt.boxplot(data, labels=algos, showmeans=True)
    plt.ylabel("Final Eval Score (mean of last K evals)")
    plt.title("Final Eval Distribution (Boxplot)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_eval_curves_mean_std(
    curves_by_algo: Dict[str, List[Tuple[List[int], List[float]]]],
    out_path: Path
) -> None:
    """
    Optional: plot mean±std eval curve across seeds.
    Aligns by eval index (not by episode), which is robust when eval steps match.
    """
    plt.figure(figsize=(7, 4))
    for algo, curves in curves_by_algo.items():
        if not curves:
            continue
        # convert to arrays aligned by eval index
        min_len = min(len(v) for _, v in curves)
        if min_len <= 1:
            continue
        vals_mat = np.array([np.array(v[-min_len:], dtype=np.float64) for _, v in curves])
        mean = np.mean(vals_mat, axis=0)
        std = np.std(vals_mat, axis=0)
        x = np.arange(min_len)
        plt.plot(x, mean, label=f"{algo} mean")
        plt.fill_between(x, mean-std, mean+std, alpha=0.2)

    plt.xlabel("Eval Index")
    plt.ylabel("eval/avg_reward")
    plt.title("Eval Curves (Mean ± Std across seeds)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-root", type=str, default="runs", help="Root dir containing run subfolders.")
    parser.add_argument("--tag", type=str, default="eval/avg_reward", help="Scalar tag to analyze.")
    parser.add_argument("--last-k", type=int, default=5, help="Use mean of last K eval points per run.")
    parser.add_argument("--algo-regex", type=str, default=r"(mmib|commnet|indep)", help="Regex to infer algo from folder name.")
    parser.add_argument("--min-evals", type=int, default=3, help="Skip runs with fewer than this many eval points.")
    parser.add_argument("--out-dir", type=str, default="analysis_out", help="Output dir for plots/results.")
    parser.add_argument("--plot-curves", action="store_true", help="Also plot mean±std eval curves across seeds.")
    args = parser.parse_args()

    log_root = Path(args.log_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gather runs
    scores_by_algo: Dict[str, List[float]] = {}
    curves_by_algo: Dict[str, List[Tuple[List[int], List[float]]]] = {}

    run_dirs = [p for p in log_root.iterdir() if p.is_dir()]
    if not run_dirs:
        print(f"[ERR] No run folders found under: {log_root.resolve()}")
        return

    for rd in sorted(run_dirs):
        algo = infer_algo_name(rd.name, args.algo_regex)
        if algo is None:
            continue

        steps, vals = load_scalar_series(rd, args.tag)
        if steps is None or vals is None:
            continue
        if len(vals) < args.min_evals:
            continue

        score = final_score_from_series(steps, vals, last_k=args.last_k)

        scores_by_algo.setdefault(algo, []).append(score)
        curves_by_algo.setdefault(algo, []).append((steps, vals))

    if not scores_by_algo:
        print("[ERR] No valid runs found. Check folder names and that events contain the tag:", args.tag)
        return

    # Convert to arrays and report
    scores_arr_by_algo = {k: np.array(v, dtype=np.float64) for k, v in scores_by_algo.items()}

    print("\n=== Final Score Summary (per run = mean of last K eval points) ===")
    for algo, arr in scores_arr_by_algo.items():
        arr2 = arr[~np.isnan(arr)]
        print(f"{algo:8s} | n={len(arr2):2d} | mean={np.mean(arr2): .3f} | std={np.std(arr2): .3f} | scores={arr2.tolist()}")

    # Significance tests (Welch t-test)
    def pv(a: str, b: str) -> float:
        if a not in scores_arr_by_algo or b not in scores_arr_by_algo:
            return float("nan")
        return welch_ttest_pvalue(scores_arr_by_algo[a], scores_arr_by_algo[b])

    print("\n=== Welch t-test (two-sided) p-values ===")
    # print common comparisons if present
    for (a, b) in [("mmib", "commnet"), ("mmib", "indep"), ("commnet", "indep")]:
        p = pv(a, b)
        if not np.isnan(p):
            print(f"{a} vs {b}: p = {p:.6f}")

    # Plots
    # keep a consistent ordering if present
    order = [x for x in ["indep", "commnet", "mmib"] if x in scores_arr_by_algo]
    ordered = {k: scores_arr_by_algo[k] for k in order}

    plot_bar_mean_std(ordered, out_dir / "bar_mean_std.png")
    plot_box(ordered, out_dir / "boxplot.png")
    print(f"\n[OK] Saved plots to: {out_dir.resolve()}")

    if args.plot_curves:
        plot_eval_curves_mean_std(curves_by_algo, out_dir / "eval_curve_mean_std.png")
        print(f"[OK] Saved curve plot to: {(out_dir / 'eval_curve_mean_std.png').resolve()}")


if __name__ == "__main__":
    main()
