import importlib
import os


def _module_to_dict(module):
    return {
        key: value
        for key, value in module.__dict__.items()
        if not key.startswith("_") and key.islower()
    }


def _load_fragment(module_name):
    module = importlib.import_module(module_name)
    return _module_to_dict(module)


def build_config(algo_name=None, env_name=None):
    algo_name = algo_name or os.getenv("ALGO", "mmib")
    env_name = env_name or os.getenv("ENV_CONFIG", "simple_spread")

    config = {}
    config.update(_load_fragment("MMIB.config.default"))
    config.update(_load_fragment(f"MMIB.config.envs.{env_name}"))
    config.update(_load_fragment(f"MMIB.config.algs.{algo_name}"))
    config["algo"] = algo_name
    config["default_algo"] = algo_name
    config["env_name"] = env_name
    config["env_config"] = env_name

    for _ in range(3):
        format_context = dict(config)
        format_context.update(
            {
                "algo": algo_name,
                "env_name": env_name,
                "seed": config.get("seed"),
                "exp_name": config.get("exp_name", ""),
                "unique_token": config.get("unique_token", ""),
                "local_results_path": config.get("local_results_path", "./results"),
            }
        )
        for key in ("exp_name", "unique_token", "log_dir", "checkpoint_dir", "wandb_run_name"):
            value = config.get(key)
            if isinstance(value, str) and "{" in value and "}" in value:
                if "{unique_token}" in value and not format_context.get("unique_token"):
                    continue
                config[key] = value.format(**format_context)
    return config


CONFIG = build_config()
globals().update(CONFIG)

__all__ = sorted(CONFIG.keys()) + ["CONFIG", "build_config"]
