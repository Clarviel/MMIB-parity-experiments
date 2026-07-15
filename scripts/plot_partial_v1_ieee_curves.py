import csv
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def find_project_root(start):
    for path in [start, *start.parents]:
        if (path / "results" / "partial_v1_seed42" / "logs").is_dir() and (path / "MMIB").is_dir():
            return path
    raise RuntimeError(f"Cannot locate the public release root from {start}")


ROOT = find_project_root(Path(__file__).resolve())
LOG_DIR = ROOT / "results" / "partial_v1_seed42" / "logs"
RESULT_DIR = ROOT / "results" / "partial_v1_seed42"
OUT_DIR = RESULT_DIR / "plots" / "ieee"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito inspired palette: colorblind-friendly and print-safe.
RUNS = {
    "MMIB": {
        "path": LOG_DIR / "partial_v1_mmib.log",
        "color": "#D55E00",
        "linestyle": "-",
        "linewidth": 2.15,
        "alpha_raw": 0.18,
        "zorder": 5,
    },
    "CommNet": {
        "path": LOG_DIR / "partial_v1_commnet.log",
        "color": "#0072B2",
        "linestyle": "--",
        "linewidth": 1.75,
        "alpha_raw": 0.16,
        "zorder": 3,
    },
    "Independent": {
        "path": LOG_DIR / "partial_v1_indep.log",
        "color": "#4D4D4D",
        "linestyle": ":",
        "linewidth": 1.85,
        "alpha_raw": 0.15,
        "zorder": 2,
    },
}

EVAL_RE = re.compile(
    r"\[Eval\] Episode (?P<episode>\d+), greedy = (?P<greedy>[-0-9.]+), "
    r"gain_from_init_greedy = (?P<gain>[-0-9.]+), step = (?P<step>\d+), "
    r"stochastic = (?P<stochastic>[-0-9.]+).*"
    r"connectivity_ratio = (?P<connectivity>[-0-9.]+), zero_receivers = (?P<zero>[-0-9.]+)"
)
EPISODE_RE = re.compile(r"Episode (?P<episode>\d+), train_reward = (?P<reward>[-0-9.]+)")


def set_journal_style():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 7.4,
            "axes.titlesize": 7.6,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.65,
            "figure.dpi": 160,
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def parse_log(path):
    eval_rows = []
    train_rows = []
    if not path.exists():
        return eval_rows, train_rows

    for line in path.read_text(errors="ignore").splitlines():
        m = EVAL_RE.search(line)
        if m:
            row = m.groupdict()
            eval_rows.append(
                {
                    "step": int(row["step"]),
                    "episode": int(row["episode"]),
                    "greedy": float(row["greedy"]),
                    "stochastic": float(row["stochastic"]),
                    "gain": float(row["gain"]),
                    "connectivity": float(row["connectivity"]),
                    "zero_receivers": float(row["zero"]),
                }
            )
            continue

        m = EPISODE_RE.search(line)
        if m:
            episode = int(m.group("episode"))
            train_rows.append(
                {
                    "episode": episode,
                    "step": episode * 200,
                    "reward": float(m.group("reward")),
                }
            )
    return eval_rows, train_rows


def load_data():
    data = {}
    for name, style in RUNS.items():
        eval_rows, train_rows = parse_log(style["path"])
        data[name] = {"eval": eval_rows, "train": train_rows}
    return data


def moving_average(values, window):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values

    window = min(window, len(values))
    out = np.empty_like(values)
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        out[idx] = values[start : idx + 1].mean()
    return out


def k_steps(rows):
    return np.asarray([row["step"] / 1000.0 for row in rows], dtype=float)


def values(rows, key):
    return np.asarray([row[key] for row in rows], dtype=float)


def beautify(ax, ylabel, xlabel=r"Environment steps ($\times 10^3$)"):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", color="#D8D8D8", linewidth=0.45, alpha=0.75)
    ax.grid(True, axis="x", color="#EEEEEE", linewidth=0.35, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(axis="both", length=2.6, width=0.55, color="#333333", pad=1.5)


def save(fig, basename):
    for ext in ("pdf", "png"):
        kwargs = {"bbox_inches": "tight"}
        if ext == "png":
            kwargs["dpi"] = 600
        fig.savefig(OUT_DIR / f"{basename}.{ext}", **kwargs)
    plt.close(fig)


def max_step(data, split):
    steps = []
    for method in RUNS:
        rows = data[method][split]
        if rows:
            steps.append(k_steps(rows)[-1])
    return max(steps) if steps else 0.0


def add_top_legend(fig, axes, ncol=3):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=ncol,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
        columnspacing=1.35,
        handlelength=2.6,
        borderaxespad=0.0,
    )


def plot_eval_metric(data, metric, name, ylabel):
    fig, ax = plt.subplots(figsize=(3.45, 2.28))
    for method, style in RUNS.items():
        rows = data[method]["eval"]
        if not rows:
            continue
        x = k_steps(rows)
        y = values(rows, metric)
        y_smooth = moving_average(y, window=3)
        ax.plot(x, y, color=style["color"], alpha=style["alpha_raw"], linewidth=0.85)
        ax.plot(
            x,
            y_smooth,
            label=method,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            zorder=style["zorder"],
        )

    ax.set_ylim(-175, -105)
    ax.set_xlim(0, max_step(data, "eval") + 20)
    beautify(ax, ylabel)
    add_top_legend(fig, [ax])
    fig.subplots_adjust(top=0.84, left=0.15, right=0.98, bottom=0.22)
    save(fig, name)


def plot_eval_two_panel(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.42), sharey=True)
    panels = [
        ("greedy", "Greedy evaluation"),
        ("stochastic", "Stochastic evaluation"),
    ]

    for ax, (metric, title) in zip(axes, panels):
        for method, style in RUNS.items():
            rows = data[method]["eval"]
            if not rows:
                continue
            x = k_steps(rows)
            y = values(rows, metric)
            y_smooth = moving_average(y, window=3)
            ax.plot(x, y, color=style["color"], alpha=style["alpha_raw"], linewidth=0.78)
            ax.plot(
                x,
                y_smooth,
                label=method,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                zorder=style["zorder"],
            )
        ax.set_title(title, pad=2.0)
        ax.set_ylim(-175, -105)
        ax.set_xlim(0, max_step(data, "eval") + 20)
        beautify(ax, "Evaluation reward")

    axes[1].set_ylabel("")
    add_top_legend(fig, axes)
    fig.subplots_adjust(top=0.80, left=0.08, right=0.99, bottom=0.22, wspace=0.06)
    save(fig, "ieee_partial_v1_eval_greedy_stochastic")


def plot_train(data):
    fig, ax = plt.subplots(figsize=(3.45, 2.28))
    for method, style in RUNS.items():
        rows = data[method]["train"]
        if not rows:
            continue
        x = k_steps(rows)
        y = values(rows, "reward")
        y_smooth = moving_average(y, window=7)
        ax.plot(x, y, color=style["color"], alpha=style["alpha_raw"] * 0.55, linewidth=0.65)
        ax.plot(
            x,
            y_smooth,
            label=method,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            zorder=style["zorder"],
        )

    ax.set_ylim(-195, -80)
    ax.set_xlim(0, max_step(data, "train") + 20)
    beautify(ax, "Training reward, MA(7)")
    add_top_legend(fig, [ax])
    fig.subplots_adjust(top=0.84, left=0.15, right=0.98, bottom=0.22)
    save(fig, "ieee_partial_v1_training_reward")


def write_summary(data):
    with (OUT_DIR / "ieee_partial_v1_summary_stats.csv").open("w", newline="") as f:
        fieldnames = [
            "method",
            "latest_step",
            "latest_greedy",
            "latest_stochastic",
            "best_step",
            "best_greedy",
            "mean_greedy_ge300k",
            "mean_stochastic_ge300k",
            "n_eval_ge300k",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method in RUNS:
            rows = data[method]["eval"]
            if not rows:
                continue
            best = max(rows, key=lambda row: row["greedy"])
            latest = rows[-1]
            subset = [row for row in rows if row["step"] >= 300000]
            writer.writerow(
                {
                    "method": method,
                    "latest_step": latest["step"],
                    "latest_greedy": latest["greedy"],
                    "latest_stochastic": latest["stochastic"],
                    "best_step": best["step"],
                    "best_greedy": best["greedy"],
                    "mean_greedy_ge300k": float(np.mean([row["greedy"] for row in subset])) if subset else "",
                    "mean_stochastic_ge300k": float(np.mean([row["stochastic"] for row in subset])) if subset else "",
                    "n_eval_ge300k": len(subset),
                }
            )


def main():
    set_journal_style()
    data = load_data()
    plot_eval_metric(data, "greedy", "ieee_partial_v1_eval_greedy", "Greedy evaluation reward")
    plot_eval_metric(data, "stochastic", "ieee_partial_v1_eval_stochastic", "Stochastic evaluation reward")
    plot_eval_two_panel(data)
    plot_train(data)
    write_summary(data)
    print(f"Saved journal-style figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
