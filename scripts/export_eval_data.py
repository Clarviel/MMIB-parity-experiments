#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path


EVAL_RE = re.compile(
    r"\[Eval\] Episode (?P<episode>\d+), greedy = (?P<greedy>[-0-9.]+), "
    r"gain_from_init_greedy = (?P<gain>[-0-9.]+), step = (?P<step>\d+), "
    r"stochastic = (?P<stochastic>[-0-9.]+).*"
    r"connectivity_ratio = (?P<connectivity>[-0-9.]+), zero_receivers = (?P<zero>[-0-9.]+)"
)


def parse_spec(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected METHOD=PATH")
    method, path = value.split("=", 1)
    return method, Path(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", action="append", required=True, type=parse_spec)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    rows = []
    for method, path in args.log:
        for line in path.read_text(errors="ignore").splitlines():
            match = EVAL_RE.search(line)
            if not match:
                continue
            item = match.groupdict()
            rows.append(
                {
                    "method": method,
                    "step": int(item["step"]),
                    "episode": int(item["episode"]),
                    "greedy": float(item["greedy"]),
                    "stochastic": float(item["stochastic"]),
                    "gain": float(item["gain"]),
                    "connectivity": float(item["connectivity"]),
                    "zero_receivers": float(item["zero"]),
                }
            )

    rows.sort(key=lambda row: (row["method"], row["step"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()

