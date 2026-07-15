import argparse
import json
import os
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from MMIB.components.utils.eval import evaluate_policy
from MMIB.components.utils.misc import load_checkpoint
from MMIB.config import build_config
from MMIB.envs import make_env
from MMIB.run.common import apply_config, build_runtime, ensure_project_root, prepare_experiment_config

ensure_project_root()


def _iter_checkpoints(checkpoint_path, include_best=False, include_latest=False):
    checkpoint_root = Path(checkpoint_path)
    if not checkpoint_root.exists():
        raise FileNotFoundError(f"Checkpoint path not found: {checkpoint_path}")

    entries = []
    for child in sorted(checkpoint_root.iterdir(), key=lambda path: path.name):
        if child.is_dir() and child.name.isdigit():
            model_path = child / "model.pt"
            if model_path.is_file():
                entries.append((int(child.name), "step", str(model_path)))

    if include_best:
        best_path = checkpoint_root / "best.pt"
        if best_path.is_file():
            entries.append((None, "best", str(best_path)))
    if include_latest:
        latest_path = checkpoint_root / "latest.pt"
        if latest_path.is_file():
            entries.append((None, "latest", str(latest_path)))

    if not entries:
        raise FileNotFoundError(f"No checkpoints found under: {checkpoint_path}")

    entries.sort(key=lambda item: (item[0] is None, item[0] if item[0] is not None else 0, item[1]))
    return entries


def _evaluate_checkpoint(config, ckpt_path, episodes, seed, stochastic_eval):
    env_eval = make_env(config["env_name"], seed=seed)
    init_obs = env_eval.reset(seed=seed)
    obs_dim = len(list(init_obs.values())[0])
    act_dim = env_eval.env.action_space(env_eval.agents[0]).n
    state_dim = int(len(env_eval.get_state())) if hasattr(env_eval, "get_state") else obs_dim * len(env_eval.agents)
    controller, learner, _ = build_runtime(config, obs_dim, act_dim, state_dim=state_dim)
    load_checkpoint(ckpt_path, controller, learner)
    avg_reward, details = evaluate_policy(
        env_eval,
        controller,
        episodes,
        seed=seed,
        algo=config["default_algo"],
        stochastic=stochastic_eval,
        return_details=True,
    )
    return avg_reward, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", type=str, required=True, help="Run checkpoint directory under results/models/<token>")
    parser.add_argument("--algo", type=str, default="mmib", choices=["mmib", "commnet", "indep"])
    parser.add_argument("--agent-type", type=str, default=None, choices=["mlp", "rnn"])
    parser.add_argument("--env-config", type=str, default="quadruped_mujoco")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--include-best", action="store_true")
    parser.add_argument("--include-latest", action="store_true")
    parser.add_argument("--stochastic-eval", action="store_true")
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    config = build_config(algo_name=args.algo, env_name=args.env_config)
    config = prepare_experiment_config(config, purpose="evaluate")
    config["seed"] = args.seed
    if args.agent_type is not None:
        config["agent_type"] = args.agent_type
    apply_config(config)

    results = []
    for step, label, ckpt_path in _iter_checkpoints(
        args.checkpoint_path,
        include_best=args.include_best,
        include_latest=args.include_latest,
    ):
        avg_reward, details = _evaluate_checkpoint(
            config=config,
            ckpt_path=ckpt_path,
            episodes=args.episodes,
            seed=args.seed,
            stochastic_eval=args.stochastic_eval,
        )
        results.append(
            {
                "step": step,
                "label": label,
                "checkpoint": ckpt_path,
                "algo": args.algo,
                "env_config": args.env_config,
                "seed": args.seed,
                "mode": "stochastic" if args.stochastic_eval else "greedy",
                "avg_reward": avg_reward,
                **details,
            }
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"[Analyze] Saved {len(results)} evaluations to {output_path}")


if __name__ == "__main__":
    main()
