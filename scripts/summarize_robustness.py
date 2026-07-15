import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt


METHOD_STYLE = {
    "mmib_ib": {"label": "MMIB (IB)", "color": "#1F4E79", "marker": "o", "linestyle": "-"},
    "mmib_noib": {"label": "MMIB (w/o IB)", "color": "#D98E04", "marker": "s", "linestyle": "--"},
}


def stats(values):
    n = len(values)
    avg = mean(values)
    sd = stdev(values) if n > 1 else 0.0
    return avg, sd, 1.96 * sd / math.sqrt(n) if n else 0.0


def write_csv(path, rows, columns):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def validate_payloads(payloads):
    expected = {
        (condition, mode)
        for condition in (
            "baseline",
            "noise_002",
            "noise_005",
            "noise_010",
            "noise_020",
            "drop_010",
            "drop_030",
            "drop_050",
            "drop_100",
        )
        for mode in ("greedy", "stochastic")
    }
    issues = []
    checks = []
    for payload in payloads:
        method = payload["method"]
        observed = {(result["name"], result["mode"]) for result in payload["results"]}
        checks.append({"method": method, "check": "condition_mode_coverage", "passed": observed == expected})
        if observed != expected:
            issues.append(f"{method}: condition/mode coverage differs from the expected matrix")
        expected_n = int(payload["episodes_per_condition"])
        expected_seeds = list(range(payload["evaluation_seed_start"], payload["evaluation_seed_start"] + expected_n))
        for result in payload["results"]:
            records = result["records"]
            rewards = [record["episode_reward"] for record in records]
            seeds = [record["environment_seed"] for record in records]
            key = f"{method}/{result['name']}/{result['mode']}"
            passed = len(records) == expected_n and seeds == expected_seeds and all(math.isfinite(value) for value in rewards)
            checks.append({"method": method, "check": key, "passed": passed})
            if not passed:
                issues.append(f"{key}: incomplete records, seed mismatch, or non-finite reward")
    return {"passed": not issues, "issues": issues, "checks": checks}


def summarize(payloads):
    rows = []
    records_by_key = {}
    for payload in payloads:
        method = payload["method"]
        for result in payload["results"]:
            rewards = [record["episode_reward"] for record in result["records"]]
            avg, sd, ci = stats(rewards)
            key = (method, result["mode"], result["name"])
            records_by_key[key] = rewards
            rows.append(
                {
                    "method": method,
                    "mode": result["mode"],
                    "condition": result["name"],
                    "channel_noise_std": result["channel_noise_std"],
                    "packet_drop_prob": result["packet_drop_prob"],
                    "episodes": len(rewards),
                    "mean_reward": avg,
                    "std_reward": sd,
                    "ci95_reward": ci,
                    "elapsed_seconds": result["elapsed_seconds"],
                }
            )

    for row in rows:
        base = records_by_key[(row["method"], row["mode"], "baseline")]
        current = records_by_key[(row["method"], row["mode"], row["condition"])]
        paired = [value - baseline for value, baseline in zip(current, base)]
        delta, delta_sd, delta_ci = stats(paired)
        row["paired_delta_from_baseline"] = delta
        row["paired_delta_std"] = delta_sd
        row["paired_delta_ci95"] = delta_ci

    comparisons = []
    for mode in ("greedy", "stochastic"):
        for condition in (
            "baseline",
            "noise_002",
            "noise_005",
            "noise_010",
            "noise_020",
            "drop_010",
            "drop_030",
            "drop_050",
            "drop_100",
        ):
            ib = records_by_key[("mmib_ib", mode, condition)]
            noib = records_by_key[("mmib_noib", mode, condition)]
            paired = [ib_value - noib_value for ib_value, noib_value in zip(ib, noib)]
            diff, diff_sd, diff_ci = stats(paired)
            comparisons.append(
                {
                    "mode": mode,
                    "condition": condition,
                    "episodes": len(paired),
                    "mmib_ib_mean_reward": mean(ib),
                    "mmib_noib_mean_reward": mean(noib),
                    "paired_ib_minus_noib": diff,
                    "paired_difference_std": diff_sd,
                    "paired_difference_ci95": diff_ci,
                }
            )
    return rows, comparisons


def plot_mode(rows, mode, output_dir):
    mode_rows = [row for row in rows if row["mode"] == mode]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25), sharey=True)
    panels = (
        (axes[0], "channel_noise_std", [0.0, 0.02, 0.05, 0.10, 0.20], "Channel noise standard deviation"),
        (axes[1], "packet_drop_prob", [0.0, 0.10, 0.30, 0.50, 1.00], "Packet drop probability"),
    )
    for axis, x_key, x_values, x_label in panels:
        for method, style in METHOD_STYLE.items():
            selected = []
            for x_value in x_values:
                condition = "baseline"
                if x_key == "channel_noise_std" and x_value > 0:
                    condition = f"noise_{int(round(x_value * 100)):03d}"
                if x_key == "packet_drop_prob" and x_value > 0:
                    condition = f"drop_{int(round(x_value * 100)):03d}"
                selected.append(next(row for row in mode_rows if row["method"] == method and row["condition"] == condition))
            axis.errorbar(
                x_values,
                [row["mean_reward"] for row in selected],
                yerr=[row["ci95_reward"] for row in selected],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.8,
                markersize=4.5,
                capsize=2.5,
                label=style["label"],
            )
        axis.set_xlabel(x_label)
        axis.grid(axis="y", color="#D9DEE5", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Average episode reward")
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle(f"Communication robustness ({mode}, seed 42, 800k)", fontsize=11)
    fig.text(0.5, 0.005, "Points show means over 100 episodes; error bars are 95% confidence intervals.", ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"ib_robustness_{mode}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_degradation(rows, mode, output_dir):
    mode_rows = [row for row in rows if row["mode"] == mode]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25), sharey=True)
    panels = (
        (axes[0], "channel_noise_std", [0.0, 0.02, 0.05, 0.10, 0.20], "Channel noise standard deviation"),
        (axes[1], "packet_drop_prob", [0.0, 0.10, 0.30, 0.50, 1.00], "Packet drop probability"),
    )
    for axis, x_key, x_values, x_label in panels:
        for method, style in METHOD_STYLE.items():
            selected = []
            for x_value in x_values:
                condition = "baseline"
                if x_key == "channel_noise_std" and x_value > 0:
                    condition = f"noise_{int(round(x_value * 100)):03d}"
                if x_key == "packet_drop_prob" and x_value > 0:
                    condition = f"drop_{int(round(x_value * 100)):03d}"
                selected.append(next(row for row in mode_rows if row["method"] == method and row["condition"] == condition))
            axis.errorbar(
                x_values,
                [row["paired_delta_from_baseline"] for row in selected],
                yerr=[row["paired_delta_ci95"] for row in selected],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.8,
                markersize=4.5,
                capsize=2.5,
                label=style["label"],
            )
        axis.axhline(0.0, color="#5D6670", linewidth=0.9, linestyle=":")
        axis.set_xlabel(x_label)
        axis.grid(axis="y", color="#D9DEE5", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Reward change from no corruption")
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle(f"Communication robustness degradation ({mode}, seed 42, 800k)", fontsize=11)
    fig.text(0.5, 0.005, "Differences are paired by environment seed; error bars are 95% confidence intervals.", ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"ib_robustness_degradation_{mode}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_markdown(path, rows, comparisons, validation):
    lines = [
        "# Partial-v1 IB robustness summary",
        "",
        "This is a seed-42 checkpoint evaluation, not a multi-seed final claim. Rewards are means over 100 episodes with common environment seeds 1000-1099.",
        "",
        f"Validation status: **{'passed' if validation['passed'] else 'failed'}**.",
        "",
    ]
    for mode in ("greedy", "stochastic"):
        lines.extend(
            [
                f"## {mode.title()}",
                "",
                "| Condition | MMIB (IB) | MMIB (w/o IB) | IB - w/o IB |",
                "|---|---:|---:|---:|",
            ]
        )
        for comparison in [item for item in comparisons if item["mode"] == mode]:
            lines.append(
                f"| {comparison['condition']} | {comparison['mmib_ib_mean_reward']:.3f} | "
                f"{comparison['mmib_noib_mean_reward']:.3f} | "
                f"{comparison['paired_ib_minus_noib']:.3f} +/- {comparison['paired_difference_ci95']:.3f} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Caveats",
            "",
            "- Both methods transmit the same two-dimensional float message, so this evaluates robustness, not physical bit-rate reduction.",
            "- Packet loss applies only to inter-agent links; the local self message is preserved.",
            "- A multi-seed conclusion requires the planned seed-43 and seed-44 paired ablations.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_root = Path(args.output_dir).resolve()
    summary_dir = output_root / "summary"
    plot_dir = output_root / "plots"
    summary_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    payloads = [json.loads(Path(path).read_text()) for path in args.input]

    validation = validate_payloads(payloads)
    (summary_dir / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    if not validation["passed"]:
        raise RuntimeError("Robustness data validation failed; inspect summary/validation.json")

    rows, comparisons = summarize(payloads)
    write_csv(summary_dir / "robustness_summary.csv", rows, list(rows[0].keys()))
    write_csv(summary_dir / "method_comparison.csv", comparisons, list(comparisons[0].keys()))
    write_markdown(summary_dir / "summary.md", rows, comparisons, validation)
    for mode in ("greedy", "stochastic"):
        plot_mode(rows, mode, plot_dir)
        plot_degradation(rows, mode, plot_dir)
    print(f"[Summary] validated and summarized robustness results under {output_root}")


if __name__ == "__main__":
    main()
