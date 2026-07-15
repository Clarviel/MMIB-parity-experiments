import argparse
import os
import sys

if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from MMIB.analysis import REGISTRY as analysis_registry
from MMIB.run import REGISTRY as run_registry
from MMIB.run.common import ensure_project_root

ensure_project_root()


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-h", "--help", action="store_true", dest="help_requested")
    parser.add_argument(
        "--group",
        type=str,
        default="run",
        choices=["run", "analysis"],
        help="Entry group to dispatch.",
    )
    parser.add_argument(
        "--entry",
        type=str,
        help="Entry name within the selected group.",
    )
    parser.add_argument(
        "--algo",
        type=str,
        default="mmib",
        choices=["mmib", "commnet", "indep"],
        help="Algorithm config name for run entries.",
    )
    parser.add_argument(
        "--env-config",
        type=str,
        default="simple_spread",
        help="Environment config name for run entries.",
    )
    args, remaining = parser.parse_known_args()

    if args.help_requested and not args.entry:
        full_parser = argparse.ArgumentParser()
        for action in parser._actions:
            if action.dest == "help_requested":
                continue
            full_parser._add_action(action)
        full_parser.print_help()
        return

    if args.help_requested:
        remaining = ["--help"] + remaining

    if not args.entry:
        raise SystemExit("main.py: error: the following arguments are required: --entry")

    if args.group == "run":
        if args.entry not in run_registry:
            raise KeyError(f"Unknown run entry: {args.entry}. Available: {sorted(run_registry.keys())}")
        if args.entry == "train":
            from MMIB.run.train import main as train_main

            sys.argv = ["train.py", "--algo", args.algo, "--env-config", args.env_config, "--run", args.entry] + remaining
            train_main()
            return
        if args.entry == "evaluate":
            from MMIB.run.evaluate import main as eval_main

            sys.argv = ["evaluate.py", "--algo", args.algo, "--env-config", args.env_config] + remaining
            eval_main()
            return
        if args.entry == "launch":
            from MMIB.run.launch import main as launch_main

            sys.argv = ["launch.py"] + remaining
            launch_main()
            return
        raise KeyError(f"Unsupported run entry dispatch: {args.entry}")
        return

    if args.entry not in analysis_registry:
        raise KeyError(
            f"Unknown analysis entry: {args.entry}. Available: {sorted(analysis_registry.keys())}"
        )
    analysis_registry[args.entry](remaining)


if __name__ == "__main__":
    main()
