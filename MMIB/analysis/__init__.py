"""Analysis entry registry for MMIB experiments."""

import importlib
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))


def _wrap(module_name, script_name):
    def _runner(argv=None):
        old_argv = sys.argv[:]
        sys.argv = [script_name] + (argv or [])
        try:
            module = importlib.import_module(f"MMIB.analysis.{module_name}")
            module.main()
        finally:
            sys.argv = old_argv

    return _runner


REGISTRY = {
    "analyze_eval": _wrap("analyze_eval", "analyze_eval.py"),
    "analyze_eval_checkpoints": _wrap("analyze_eval_checkpoints", "analyze_eval_checkpoints.py"),
    "plot_curves_exp1_1": _wrap("plot_curves_exp1_1", "plot_curves_exp1_1.py"),
    "plot_curves_exp1_2": _wrap("plot_curves_exp1_2", "plot_curves_exp1_2.py"),
    "plot_curves_exp2_1": _wrap("plot_curves_exp2_1", "plot_curves_exp2_1.py"),
    "plot_curves_exp2_2": _wrap("plot_curves_exp2_2", "plot_curves_exp2_2.py"),
    "visualize_mujoco_real": _wrap("visualize_mujoco_real", "visualize_mujoco_real.py"),
}

__all__ = ["REGISTRY"]
