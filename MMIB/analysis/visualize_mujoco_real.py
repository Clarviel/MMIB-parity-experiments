import argparse
import os
import platform
import shlex
import sys
import sysconfig
import time
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from MMIB.components.utils.misc import load_checkpoint, set_seed
from MMIB.config import build_config
from MMIB.envs import make_env
from MMIB.run.common import apply_config, build_runtime, ensure_project_root, prepare_experiment_config

ensure_project_root()

try:
    import mujoco
    import mujoco.viewer
except ImportError:
    mujoco = None


def _configure_camera(viewer, env):
    viewer.cam.azimuth = 110
    viewer.cam.elevation = -35
    viewer.cam.distance = max(float(getattr(env, "world_limit", 5.0)) * 2.8, 11.0)
    viewer.cam.lookat[:] = np.array([0.0, 0.0, 0.0], dtype=np.float64)


def _policy_actions(env, controller, algo, hidden_state=None):
    obs = env._get_obs_dict()
    _, h_list, h_all, next_hidden_state = controller.encode_obs_dict(obs, env.agents, hidden_state=hidden_state)
    comm_matrix = controller.build_comm_matrix(env, algo)
    msg_all, _ = controller.encode_messages(h_all, comm_matrix.unsqueeze(0), algo)
    msg_list = [msg_all[0, i, :] for i in range(len(env.agents))]
    actions_dict, _, _, _ = controller.sample_actions(
        h_list,
        msg_list,
        env.agents,
        explore=False,
        action_mode="greedy",
    )
    return actions_dict, next_hidden_state


def _random_actions(env):
    return {agent: int(env.action_space(agent).sample()) for agent in env.agents}


def _launch_viewer(env):
    try:
        return mujoco.viewer.launch_passive(env.model, env.data)
    except RuntimeError as exc:
        message = str(exc)
        if platform.system() == "Darwin" and "mjpython" in message:
            mjpython = os.path.join(sysconfig.get_path("scripts"), "mjpython")
            mjpython_cmd = shlex.quote(mjpython if os.path.exists(mjpython) else "mjpython")
            script_cmd = shlex.quote(os.path.abspath(__file__))
            arg_cmd = " ".join(shlex.quote(x) for x in sys.argv[1:])
            run_cmd = f"{mjpython_cmd} {script_cmd}" + (f" {arg_cmd}" if arg_cmd else "")
            raise RuntimeError(
                message
                + "\n\nOn macOS, run visualization with:\n"
                + f"  {run_cmd}"
            ) from exc
        raise


def main():
    if mujoco is None:
        raise ImportError("MuJoCo python package is not installed. Please install with: pip install mujoco")

    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", type=str, default="mmib", choices=["mmib", "commnet", "indep"])
    parser.add_argument("--agent-type", type=str, default=None, choices=["mlp", "rnn"])
    parser.add_argument("--env-config", type=str, default="quadruped_mujoco")
    parser.add_argument("--mode", type=str, default="random", choices=["random", "policy"])
    parser.add_argument("--ckpt", type=str, default="", help="Required when --mode policy")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    config = build_config(algo_name=args.algo, env_name=args.env_config)
    config = prepare_experiment_config(config, purpose="evaluate")
    config["seed"] = args.seed
    if args.agent_type is not None:
        config["agent_type"] = args.agent_type
    apply_config(config)
    set_seed(args.seed)

    env = make_env(args.env_config, seed=args.seed)
    if not hasattr(env, "model") or not hasattr(env, "data"):
        raise ValueError("Visualization currently supports only MuJoCo-backed environments.")

    controller = learner = None
    if args.mode == "policy":
        if not args.ckpt:
            raise ValueError("--mode policy requires --ckpt")
        init_obs = env.reset(seed=args.seed)
        obs_dim = len(list(init_obs.values())[0])
        act_dim = env.env.action_space(env.agents[0]).n
        state_dim = int(len(env.get_state())) if hasattr(env, "get_state") else obs_dim * len(env.agents)
        controller, learner, _ = build_runtime(config, obs_dim, act_dim, state_dim=state_dim)
        load_checkpoint(args.ckpt, controller, learner)

    viewer_ctx = _launch_viewer(env)
    step_dt = 1.0 / max(args.fps, 1)
    with viewer_ctx as viewer:
        _configure_camera(viewer, env)
        for episode in range(args.episodes):
            if not viewer.is_running():
                break
            obs = env.reset(seed=args.seed + episode)
            hidden_state = controller.init_hidden(batch_size=1) if controller is not None else None
            _configure_camera(viewer, env)
            episode_reward = 0.0
            print(f"\n=== Episode {episode + 1}/{args.episodes} ===")
            for t in range(config["max_cycles"]):
                t0 = time.time()
                if args.mode == "random":
                    actions = _random_actions(env)
                else:
                    actions, hidden_state = _policy_actions(env, controller, args.algo, hidden_state=hidden_state)
                obs, rewards, dones, infos = env.step(actions)
                episode_reward += float(np.mean(list(rewards.values())))
                viewer.sync()
                if infos and env.agents and t % 10 == 0:
                    info = infos[env.agents[0]]
                    print(
                        f"t={t:03d} reward={np.mean(list(rewards.values())):.3f} "
                        f"goal_dist={info.get('goal_dist', 0.0):.3f} "
                        f"formation={info.get('formation_error', 0.0):.3f} "
                        f"collisions={info.get('collision_count', 0)}"
                    )
                if all(dones.values()):
                    break
                elapsed = time.time() - t0
                if elapsed < step_dt:
                    time.sleep(step_dt - elapsed)
            print(f"[Episode done] total_reward={episode_reward:.3f}")


if __name__ == "__main__":
    main()
