import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from MMIB.components.utils.misc import load_checkpoint, set_seed
from MMIB.config import build_config
from MMIB.run.common import apply_config, build_runtime, ensure_project_root, prepare_experiment_config


ensure_project_root()


CONDITIONS = (
    {"name": "baseline", "channel_noise_std": 0.0, "packet_drop_prob": 0.0},
    {"name": "noise_002", "channel_noise_std": 0.02, "packet_drop_prob": 0.0},
    {"name": "noise_005", "channel_noise_std": 0.05, "packet_drop_prob": 0.0},
    {"name": "noise_010", "channel_noise_std": 0.10, "packet_drop_prob": 0.0},
    {"name": "noise_020", "channel_noise_std": 0.20, "packet_drop_prob": 0.0},
    {"name": "drop_010", "channel_noise_std": 0.0, "packet_drop_prob": 0.10},
    {"name": "drop_030", "channel_noise_std": 0.0, "packet_drop_prob": 0.30},
    {"name": "drop_050", "channel_noise_std": 0.0, "packet_drop_prob": 0.50},
    {"name": "drop_100", "channel_noise_std": 0.0, "packet_drop_prob": 1.00},
)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _evaluate_condition(config, controller, condition, episodes, seed, stochastic):
    import MMIB.controllers.mmib_controller as controller_config
    from MMIB.envs import make_env
    from MMIB.runners import EpisodeRunner

    controller_config.channel_noise_std = float(condition["channel_noise_std"])
    controller_config.comm_packet_drop_prob = float(condition["packet_drop_prob"])
    set_seed(seed)

    env = make_env(config["env_name"], seed=seed)
    runner = EpisodeRunner(env, controller, controller.act_dim, config["default_algo"])
    records = []
    started = time.time()
    try:
        for episode_idx in range(episodes):
            output = runner.run(
                seed=seed + episode_idx,
                test_mode=True,
                explore_override=stochastic,
                log_debug=False,
            )
            record = {
                "episode_index": episode_idx,
                "environment_seed": seed + episode_idx,
                "episode_reward": float(output["episode_reward"]),
            }
            for key, value in (output.get("episode_metrics") or {}).items():
                record[key] = float(value)
            records.append(record)
    finally:
        if hasattr(env, "close"):
            env.close()

    return {
        **condition,
        "mode": "stochastic" if stochastic else "greedy",
        "episodes": episodes,
        "elapsed_seconds": time.time() - started,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--method-label", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output", required=True)
    parser.add_argument("--algo", default="mmib", choices=["mmib", "commnet", "indep"])
    parser.add_argument("--env-config", default="simple_spread")
    args = parser.parse_args()

    checkpoint = str(Path(args.checkpoint).resolve())
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config = build_config(algo_name=args.algo, env_name=args.env_config)
    config = prepare_experiment_config(config, purpose="evaluate")
    config["seed"] = args.seed
    apply_config(config)

    from MMIB.envs import make_env

    probe_env = make_env(config["env_name"], seed=args.seed)
    init_obs = probe_env.reset(seed=args.seed)
    obs_dim = len(list(init_obs.values())[0])
    act_dim = int(probe_env.env.action_space(probe_env.agents[0]).n)
    state_dim = int(len(probe_env.get_state())) if hasattr(probe_env, "get_state") else obs_dim * len(probe_env.agents)
    if hasattr(probe_env, "close"):
        probe_env.close()

    controller, learner, _ = build_runtime(config, obs_dim, act_dim, state_dim=state_dim)
    load_checkpoint(checkpoint, controller, learner, map_location=config["device"])

    payload = {
        "schema_version": 1,
        "method": args.method_label,
        "checkpoint": checkpoint,
        "checkpoint_sha256": _sha256(checkpoint),
        "evaluation_seed_start": args.seed,
        "episodes_per_condition": args.episodes,
        "device": config["device"],
        "environment": config["env_name"],
        "obs_dim": int(obs_dim),
        "action_dim": act_dim,
        "settings": {
            "simple_spread_obs_mode": config.get("simple_spread_obs_mode"),
            "partial_visible_landmarks": config.get("partial_visible_landmarks"),
            "comm_link_model": config.get("comm_link_model"),
            "comm_radius": config.get("comm_radius"),
            "msg_dim": config.get("msg_dim"),
            "beta_ib": config.get("beta_ib"),
            "use_mean_field": config.get("use_mean_field"),
            "encoder_surrogate_mode": config.get("encoder_surrogate_mode"),
            "include_self_message": config.get("include_self_message"),
        },
        "results": [],
    }

    for condition in CONDITIONS:
        for stochastic in (False, True):
            result = _evaluate_condition(
                config=config,
                controller=controller,
                condition=condition,
                episodes=args.episodes,
                seed=args.seed,
                stochastic=stochastic,
            )
            payload["results"].append(result)
            with output_path.open("w") as handle:
                json.dump(payload, handle, indent=2)
            rewards = [record["episode_reward"] for record in result["records"]]
            print(
                f"[Robustness] method={args.method_label} condition={condition['name']} "
                f"mode={result['mode']} episodes={len(rewards)} "
                f"avg_reward={sum(rewards) / len(rewards):.3f} "
                f"elapsed={result['elapsed_seconds']:.1f}s",
                flush=True,
            )

    print(f"[Robustness] saved {len(payload['results'])} condition/mode evaluations to {output_path}")


if __name__ == "__main__":
    main()
