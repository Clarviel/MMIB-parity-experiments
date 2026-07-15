import argparse
import json
import os
import sys

if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from MMIB.components.utils.misc import load_checkpoint, resolve_checkpoint_path, set_seed
from MMIB.config import build_config
from MMIB.run.common import apply_config, build_runtime, ensure_project_root, prepare_experiment_config

ensure_project_root()


def run(config):
    config = prepare_experiment_config(config, purpose="evaluate")
    apply_config(config)
    from MMIB.components.utils.eval import evaluate_policy
    from MMIB.envs import make_env

    device = config["device"]
    set_seed(config["seed"])

    env_eval = make_env(config["env_name"])
    init_obs = env_eval.reset()
    obs_dim = len(list(init_obs.values())[0])
    act_dim = env_eval.env.action_space(env_eval.agents[0]).n
    state_dim = int(len(env_eval.get_state())) if hasattr(env_eval, "get_state") else obs_dim * len(env_eval.agents)

    controller, learner, _ = build_runtime(config, obs_dim, act_dim, state_dim=state_dim)

    ckpt = resolve_checkpoint_path(
        ckpt=config.get("ckpt"),
        checkpoint_path=config.get("checkpoint_path"),
        load_step=config.get("load_step", 0),
    )
    if ckpt is None:
        raise ValueError("Either --ckpt or --checkpoint-path must be provided for evaluation")

    load_checkpoint(ckpt, controller, learner)
    avg_reward, details = evaluate_policy(
        env_eval,
        controller,
        config["episodes"],
        seed=config["seed"],
        algo=config["default_algo"],
        stochastic=config.get("stochastic_eval", False),
        return_details=True,
    )
    mode = "stochastic" if config.get("stochastic_eval", False) else "greedy"
    summary = f"[Eval] mode={mode}, avg_reward = {avg_reward:.3f}"
    if details:
        summary += (
            f", success = {details.get('success_rate', 0.0):.3f}"
            f", time_to_goal = {details.get('time_to_goal', 0.0):.2f}"
            f", formation_error = {details.get('formation_error', 0.0):.4f}"
            f", collision_rate = {details.get('collision_rate', 0.0):.4f}"
            f", connectivity_ratio = {details.get('connectivity_ratio', 0.0):.4f}"
            f", zero_receivers = {details.get('zero_receivers', 0.0):.4f}"
        )
    print(summary)

    os.makedirs(os.path.dirname(config["output"]) or ".", exist_ok=True)
    with open(config["output"], "w") as f:
        payload = {"avg_reward": avg_reward, "seed": config["seed"], "mode": mode}
        payload.update(details)
        json.dump(payload, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="", help="path to a specific checkpoint file")
    parser.add_argument("--checkpoint-path", type=str, default=os.getenv("CHECKPOINT_PATH", ""), help="checkpoint directory to load from")
    parser.add_argument("--load-step", type=int, default=int(os.getenv("LOAD_STEP", 0)), help="timestep checkpoint to load, 0 for latest")
    parser.add_argument("--exp-name", type=str, default=os.getenv("EXP_NAME", ""), help="experiment name for output organization")
    parser.add_argument("--unique-token", type=str, default=os.getenv("UNIQUE_TOKEN", ""), help="run token for output organization")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=str, default="results/eval.json")
    parser.add_argument("--stochastic-eval", action="store_true", help="sample actions during evaluation instead of greedy argmax")
    parser.add_argument("--algo", type=str, default=os.getenv("ALGO", "mmib"), choices=["mmib", "commnet", "indep"])
    parser.add_argument("--agent-type", type=str, default=None, choices=["mlp", "rnn"])
    parser.add_argument("--env-config", type=str, default=os.getenv("ENV_CONFIG", "simple_spread"))
    args = parser.parse_args()

    config = build_config(algo_name=args.algo, env_name=args.env_config)
    config["ckpt"] = args.ckpt
    config["checkpoint_path"] = args.checkpoint_path
    config["load_step"] = args.load_step
    config["exp_name"] = args.exp_name or config.get("exp_name", "")
    config["unique_token"] = args.unique_token or config.get("unique_token", "")
    config["episodes"] = args.episodes
    config["seed"] = args.seed
    config["output"] = args.output
    config["stochastic_eval"] = args.stochastic_eval
    if args.agent_type is not None:
        config["agent_type"] = args.agent_type
    run(config)


if __name__ == "__main__":
    main()
