import os
import sys
from datetime import datetime
from pathlib import Path


def ensure_project_root() -> None:
    if __package__ is None or __package__ == "":
        project_root = Path(__file__).resolve().parents[2]
        project_root_str = str(project_root)
        if project_root_str not in sys.path:
            sys.path.append(project_root_str)


def apply_config(config) -> None:
    import MMIB.config as global_config

    global_config.CONFIG = config
    global_config.__dict__.update(config)


def build_runtime(config, obs_dim, act_dim, state_dim=None):
    from MMIB.components import make_buffer
    from MMIB.controllers import make_controller
    from MMIB.learners import make_learner

    controller = make_controller(config["controller"], obs_dim, act_dim, config["device"])
    learner = make_learner(
        config["learner"],
        controller,
        act_dim,
        config["device"],
        config["default_algo"],
        state_dim=state_dim,
    )
    replay_buffer = make_buffer(
        config["buffer"],
        config["replay_capacity"],
        device=config["device"],
    )
    return controller, learner, replay_buffer


def prepare_experiment_config(config, purpose="train"):
    config = dict(config)
    if not config.get("exp_name"):
        config["exp_name"] = f"{config['default_algo']}_{config['env_name']}"
    if purpose == "train" and not config.get("unique_token"):
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        config["unique_token"] = f"{config['exp_name']}__seed_{config['seed']}__{timestamp}"

    for _ in range(3):
        format_context = dict(config)
        format_context.setdefault("local_results_path", "./results")
        for key in ("exp_name", "unique_token", "log_dir", "checkpoint_dir", "wandb_run_name"):
            value = config.get(key)
            if isinstance(value, str) and "{" in value and "}" in value:
                config[key] = value.format(**format_context)
    return config
