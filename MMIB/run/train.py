import argparse
import json
import os
import sys
from collections import defaultdict

if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from MMIB.components.utils.logger import Logger
from MMIB.components.utils.misc import load_checkpoint, resolve_checkpoint_path, save_checkpoint, set_seed
from MMIB.config import build_config
from MMIB.run.common import apply_config, build_runtime, ensure_project_root, prepare_experiment_config

ensure_project_root()


def _phase_log(enabled, message):
    if enabled:
        print(message, flush=True)


TRAIN_TB_KEY_ALLOWLIST = {
    "train/episode_reward",
    "train/task/success_rate",
    "train/task/formation_error",
    "train/task/collision_rate",
    "train/task/connectivity_ratio",
    "train/critic_loss",
    "train/mine_estimate",
    "train/encoder_loss",
    "train/encoder_updated",
    "train/encoder_nonfinite_skipped",
    "train/encoder_value_loss",
    "train/encoder_value_loss_raw",
    "train/encoder_value_loss_h_baseline",
    "train/encoder_gain_loss",
    "train/encoder_ib_loss",
    "train/encoder_ib_penalty",
    "train/encoder_effective_beta",
    "train/encoder_msg_reg_loss",
    "train/encoder_msg_sat_ratio",
    "train/encoder_msg_sat_loss",
    "train/encoder_mi_estimate",
    "train/encoder_grad_norm",
    "train/policy_entropy",
}

RECENT_PRINT_KEYS = [
    "eval/avg_reward_greedy",
    "eval/reward_gain_from_init_greedy",
    "eval/avg_reward_stochastic",
    "train/episode_reward",
    "train/critic_loss",
    "train/mine_estimate",
    "train/encoder_value_loss",
    "train/encoder_value_loss_h_baseline",
    "train/encoder_gain_loss",
    "train/encoder_ib_loss",
    "train/encoder_ib_penalty",
    "train/encoder_msg_reg_loss",
    "train/encoder_mi_estimate",
    "train/policy_entropy",
    "train/task/connectivity_ratio",
]

RECENT_PRINT_LATEST_KEYS = {
    "eval/avg_reward_greedy",
    "eval/reward_gain_from_init_greedy",
    "eval/avg_reward_stochastic",
}


def _should_log_train_tb(stat_key):
    return stat_key in TRAIN_TB_KEY_ALLOWLIST


def _is_encoder_train_key(stat_key):
    return stat_key.startswith("train/encoder_")


def run(config):
    config = prepare_experiment_config(config, purpose="train")
    apply_config(config)
    from MMIB.components.utils.eval import evaluate_policy
    from MMIB.envs import make_env
    from MMIB.runners import make_runner

    batch_size = config["batch_size"]
    checkpoint_dir = config["checkpoint_dir"]
    device = config["device"]
    eval_episodes = config["eval_episodes"]
    eval_interval_steps = config["eval_interval_steps"]
    # Keep this configurable: full experiment runs often want an initial
    # baseline, while smoke/profiling runs should be able to start immediately.
    eval_before_training = bool(config.get("eval_before_training", True))
    config["eval_before_training"] = eval_before_training
    log_dir = config["log_dir"]
    max_episodes = config["max_episodes"]
    mine_pretrain_steps = config["mine_pretrain_steps"]
    save_best = config["save_best"]
    save_checkpoint_interval = config["save_checkpoint_interval"]
    seed = config["seed"]
    train_updates_per_step = config["train_updates_per_step"]
    train_interval_steps = max(1, int(config.get("train_interval_steps", 1)))
    warmup_steps = config["warmup_steps"]
    use_wandb = config["use_wandb"]
    wandb_project = config["wandb_project"]
    wandb_run_name = config["wandb_run_name"]
    algo = config["default_algo"]
    is_mmib_algo = algo == "mmib"
    log_interval = config["log_interval"]
    learner_log_interval = config["learner_log_interval"]
    resume = config.get("resume")
    checkpoint_path = config.get("checkpoint_path")
    load_step = config.get("load_step", 0)
    debug_phase_logs = config.get("debug_phase_logs", False)
    train_tb_log_interval = max(1, int(config.get("train_tb_log_interval", 100)))
    eval_stochastic = bool(config.get("eval_stochastic", True))

    set_seed(seed)
    eval_seed = seed + 2025
    env_name = config["env_name"]
    _phase_log(debug_phase_logs, f"[Phase:train] make_env train env={env_name} seed={seed}")
    env_train = make_env(env_name, seed=seed)
    _phase_log(debug_phase_logs, f"[Phase:train] make_env eval env={env_name} seed={seed + 9999}")
    env_eval = make_env(env_name, seed=seed + 9999)

    print(f"Using device: {device}")
    print(f"Algorithm: {algo}")
    print(f"Run token: {config['unique_token']}")

    _phase_log(debug_phase_logs, "[Phase:train] env_train.reset start")
    init_obs = env_train.reset()
    _phase_log(debug_phase_logs, "[Phase:train] env_train.reset done")
    obs_dim = len(list(init_obs.values())[0])
    act_dim = env_train.env.action_space(env_train.agents[0]).n
    state_dim = int(len(env_train.get_state())) if hasattr(env_train, "get_state") else obs_dim * len(env_train.agents)
    print("obs_dim =", obs_dim, " act_dim =", act_dim)

    _phase_log(debug_phase_logs, "[Phase:train] build_runtime start")
    controller, learner, replay_buffer = build_runtime(config, obs_dim, act_dim, state_dim=state_dim)
    _phase_log(debug_phase_logs, "[Phase:train] build_runtime done")
    runner_kwargs = {}
    if config["runner"] == "parallel":
        runner_kwargs = {
            "env_name": env_name,
            "parallel_envs": config["parallel_envs"],
            "seed": seed,
        }
    _phase_log(debug_phase_logs, f"[Phase:train] make_runner start runner={config['runner']}")
    runner = make_runner(config["runner"], env_train, controller, act_dim, algo, **runner_kwargs)
    _phase_log(debug_phase_logs, "[Phase:train] make_runner done")
    logger = Logger(
        log_dir=log_dir,
        use_wandb=use_wandb,
        wandb_config=dict(project=wandb_project, run_name=wandb_run_name),
    )
    os.makedirs(checkpoint_dir, exist_ok=True)
    with open(os.path.join(checkpoint_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, sort_keys=True, default=str)

    best_eval_reward = -1e9
    init_eval_reward_greedy = None
    init_eval_reward_stochastic = None
    start_episode = 0
    global_step = 0
    last_log_step = 0
    last_ckpt_step = 0
    recent_train_metrics = defaultdict(list)
    mine_pretrain_done_step = warmup_steps + mine_pretrain_steps
    mine_ready = (not is_mmib_algo) or mine_pretrain_steps <= 0
    last_eval_step = 0
    last_eval_episode = -1

    def run_eval(eval_episode_index):
        nonlocal best_eval_reward, init_eval_reward_greedy, init_eval_reward_stochastic
        _phase_log(debug_phase_logs, f"[Phase:train] run_eval start episode={eval_episode_index} step={global_step}")
        _phase_log(debug_phase_logs, "[Phase:train] run_eval greedy start")
        avg_eval_reward_greedy, greedy_details = evaluate_policy(
            env_eval,
            controller,
            eval_episodes,
            seed=eval_seed,
            algo=algo,
            stochastic=False,
            return_details=True,
            phase_debug=debug_phase_logs,
            phase_prefix="eval-greedy",
        )
        _phase_log(debug_phase_logs, f"[Phase:train] run_eval greedy done reward={avg_eval_reward_greedy:.3f}")
        avg_eval_reward_stochastic = None
        eval_gap = None
        if eval_stochastic:
            _phase_log(debug_phase_logs, "[Phase:train] run_eval stochastic start")
            avg_eval_reward_stochastic = evaluate_policy(
                env_eval,
                controller,
                eval_episodes,
                seed=eval_seed + 10000,
                algo=algo,
                stochastic=True,
                phase_debug=debug_phase_logs,
                phase_prefix="eval-stochastic",
            )
            _phase_log(debug_phase_logs, f"[Phase:train] run_eval stochastic done reward={avg_eval_reward_stochastic:.3f}")
            eval_gap = avg_eval_reward_stochastic - avg_eval_reward_greedy
        if eval_episode_index == -1 or init_eval_reward_greedy is None:
            init_eval_reward_greedy = avg_eval_reward_greedy
            if avg_eval_reward_stochastic is not None:
                init_eval_reward_stochastic = avg_eval_reward_stochastic
        reward_gain_greedy = avg_eval_reward_greedy - init_eval_reward_greedy
        reward_gain_stochastic = (
            avg_eval_reward_stochastic - init_eval_reward_stochastic
            if avg_eval_reward_stochastic is not None and init_eval_reward_stochastic is not None
            else None
        )
        summary = (
            f"[Eval] Episode {eval_episode_index}, greedy = {avg_eval_reward_greedy:.3f}, "
            f"gain_from_init_greedy = {reward_gain_greedy:.3f}, step = {global_step}"
        )
        if avg_eval_reward_stochastic is None:
            summary += ", stochastic = skipped"
        else:
            summary += (
                f", stochastic = {avg_eval_reward_stochastic:.3f}, "
                f"gap = {eval_gap:.3f}"
            )
        if greedy_details:
            summary += (
                f", success = {greedy_details.get('success_rate', 0.0):.3f}"
                f", time_to_goal = {greedy_details.get('time_to_goal', 0.0):.2f}"
                f", formation_error = {greedy_details.get('formation_error', 0.0):.4f}"
                f", collision_rate = {greedy_details.get('collision_rate', 0.0):.4f}"
                f", connectivity_ratio = {greedy_details.get('connectivity_ratio', 0.0):.4f}"
                f", zero_receivers = {greedy_details.get('zero_receivers', 0.0):.4f}"
            )
        print(summary)
        logger.log_stat("eval/avg_reward_greedy", avg_eval_reward_greedy, global_step)
        logger.log_stat("eval/init_reward_greedy", init_eval_reward_greedy, global_step)
        logger.log_stat("eval/reward_gain_from_init_greedy", reward_gain_greedy, global_step)
        if avg_eval_reward_stochastic is not None:
            logger.log_stat("eval/avg_reward_stochastic", avg_eval_reward_stochastic, global_step)
            logger.log_stat("eval/stochastic_minus_greedy", eval_gap, global_step)
            logger.log_stat("eval/init_reward_stochastic", init_eval_reward_stochastic, global_step)
            logger.log_stat("eval/reward_gain_from_init_stochastic", reward_gain_stochastic, global_step)
        for key, value in greedy_details.items():
            logger.log_stat(f"eval/{key}", value, global_step)

        if save_best and avg_eval_reward_greedy > best_eval_reward:
            best_eval_reward = avg_eval_reward_greedy
            best_step_dir_path = os.path.join(checkpoint_dir, "best", "model.pt")
            save_path = os.path.join(checkpoint_dir, "best.pt")
            save_checkpoint(
                save_path,
                controller,
                learner,
                eval_episode_index,
                global_step=global_step,
                extra={
                    "best_eval_reward": best_eval_reward,
                    "init_eval_reward_greedy": init_eval_reward_greedy,
                    "init_eval_reward_stochastic": init_eval_reward_stochastic,
                },
            )
            save_checkpoint(
                best_step_dir_path,
                controller,
                learner,
                eval_episode_index,
                global_step=global_step,
                extra={
                    "best_eval_reward": best_eval_reward,
                    "init_eval_reward_greedy": init_eval_reward_greedy,
                    "init_eval_reward_stochastic": init_eval_reward_stochastic,
                },
            )

    resume_source = resume or resolve_checkpoint_path(checkpoint_path=checkpoint_path, load_step=load_step)
    if resume_source:
        if not os.path.exists(resume_source):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_source}")
        resume_state = load_checkpoint(
            resume_source,
            controller,
            learner,
        )
        controller.move_to_device()
        start_episode = (resume_state.get("episode") or -1) + 1
        global_step = resume_state.get("global_step") or 0
        last_ckpt_step = global_step
        last_log_step = global_step
        last_eval_step = global_step
        last_eval_episode = start_episode - 1
        mine_ready = (not is_mmib_algo) or mine_pretrain_steps <= 0 or global_step >= mine_pretrain_done_step
        extra = resume_state.get("extra")
        if extra and "best_eval_reward" in extra:
            best_eval_reward = extra["best_eval_reward"]
            init_eval_reward_greedy = extra.get("init_eval_reward_greedy")
            init_eval_reward_stochastic = extra.get("init_eval_reward_stochastic")
        print(f"[Resume] loaded {resume_source} (episode={start_episode}, best_eval={best_eval_reward:.3f})")

    if eval_before_training and start_episode == 0:
        _phase_log(debug_phase_logs, "[Phase:train] eval_before_training start")
        run_eval(-1)
        _phase_log(debug_phase_logs, "[Phase:train] eval_before_training done")

    for episode in range(start_episode, max_episodes):
        _phase_log(debug_phase_logs, f"[Phase:train] runner.run start episode={episode} step={global_step}")
        runner_output = runner.run(
            seed=seed + episode,
            replay_buffer=None,
            global_step=global_step,
            test_mode=False,
        )
        _phase_log(
            debug_phase_logs,
            f"[Phase:train] runner.run done episode={episode} reward={runner_output['episode_reward']:.3f} steps={runner_output['episode_steps']}",
        )
        episode_batch = runner_output.get("episode_batch")
        if episode_batch is not None:
            if hasattr(replay_buffer, "insert_episode_batch"):
                replay_buffer.insert_episode_batch(episode_batch)
            else:
                for transition in episode_batch.flatten():
                    replay_buffer.push(transition)
        episode_reward = runner_output["episode_reward"]
        for key, value in runner_output.get("stats", {}).items():
            stat_key = f"train/{key}"
            recent_train_metrics[stat_key].append(value)
            if _should_log_train_tb(stat_key):
                logger.log_stat(stat_key, value, global_step)
        for _ in range(runner_output["global_step_delta"]):
            global_step += 1
            if is_mmib_algo and not mine_ready:
                mine_ready = global_step >= mine_pretrain_done_step
            train_due = global_step % train_interval_steps == 0
            if train_due and replay_buffer.can_sample(batch_size) and global_step >= warmup_steps:
                mine_step = global_step - warmup_steps
                mine_losses = learner.maybe_pretrain_mine(replay_buffer, mine_step)
                if mine_losses:
                    mean_mine_loss = sum(loss for loss, _ in mine_losses) / len(mine_losses)
                    mean_mi_estimate = sum(mi for _, mi in mine_losses) / len(mine_losses)
                    recent_train_metrics["train/mine_loss"].append(mean_mine_loss)
                    recent_train_metrics["train/mine_estimate"].append(mean_mi_estimate)
                    if global_step % train_tb_log_interval == 0 and _should_log_train_tb("train/mine_estimate"):
                        logger.log_stat("train/mine_estimate", mean_mi_estimate, global_step)
                    mine_ready = (not is_mmib_algo) or (mine_step >= mine_pretrain_steps)
            if train_due and replay_buffer.can_sample(batch_size) and global_step >= warmup_steps and mine_ready:
                for _update in range(train_updates_per_step):
                    metrics = learner.actor_critic_update(replay_buffer, global_step=global_step)
                    encoder_updated = float(metrics.get("encoder_updated", 0.0)) > 0.0
                    for key, value in metrics.items():
                        stat_key = f"train/{key}"
                        recent_train_metrics[stat_key].append(value)
                        if not _should_log_train_tb(stat_key):
                            continue
                        if _is_encoder_train_key(stat_key):
                            if not encoder_updated:
                                continue
                            should_log = learner.train_steps % train_tb_log_interval == 0
                        else:
                            should_log = global_step % train_tb_log_interval == 0
                        if should_log:
                            logger.log_stat(stat_key, value, global_step)

        logger.log_stat("train/episode_reward", episode_reward, episode)
        if episode % log_interval == 0:
            print(f"Episode {episode}, train_reward = {episode_reward:.3f}")

        should_eval = global_step - last_eval_step >= eval_interval_steps
        if should_eval:
            run_eval(episode)
            last_eval_step = global_step
            last_eval_episode = episode

        if global_step - last_ckpt_step >= save_checkpoint_interval:
            last_ckpt_step = global_step
            step_save_path = os.path.join(checkpoint_dir, str(global_step), "model.pt")
            save_path = os.path.join(checkpoint_dir, "latest.pt")
            save_checkpoint(
                step_save_path,
                controller,
                learner,
                episode,
                global_step=global_step,
                extra={
                    "best_eval_reward": best_eval_reward,
                    "init_eval_reward_greedy": init_eval_reward_greedy,
                    "init_eval_reward_stochastic": init_eval_reward_stochastic,
                },
            )
            save_checkpoint(
                save_path,
                controller,
                learner,
                episode,
                global_step=global_step,
                extra={
                    "best_eval_reward": best_eval_reward,
                    "init_eval_reward_greedy": init_eval_reward_greedy,
                    "init_eval_reward_stochastic": init_eval_reward_stochastic,
                },
            )

        if global_step - last_log_step >= learner_log_interval and recent_train_metrics:
            logger.print_recent_stats(
                keys=RECENT_PRINT_KEYS,
                latest_keys=RECENT_PRINT_LATEST_KEYS,
                recent_data=recent_train_metrics,
            )
            recent_train_metrics.clear()
            last_log_step = global_step

    if hasattr(runner, "close"):
        runner.close()
    logger.summary()
    logger.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None, help="path to checkpoint to resume from")
    parser.add_argument("--checkpoint-path", type=str, default=os.getenv("CHECKPOINT_PATH", ""), help="checkpoint directory to load from")
    parser.add_argument("--load-step", type=int, default=int(os.getenv("LOAD_STEP", 0)), help="timestep checkpoint to load, 0 for latest")
    parser.add_argument("--exp-name", type=str, default=os.getenv("EXP_NAME", ""), help="experiment name used in output directory naming")
    parser.add_argument("--unique-token", type=str, default=os.getenv("UNIQUE_TOKEN", ""), help="fully-qualified run token for outputs")
    parser.add_argument("--algo", type=str, default=os.getenv("ALGO", "mmib"), choices=["mmib", "commnet", "indep"], help="training algorithm")
    parser.add_argument("--agent-type", type=str, default=None, choices=["mlp", "rnn"], help="agent backbone type")
    parser.add_argument("--env-config", type=str, default=os.getenv("ENV_CONFIG", "simple_spread"), help="environment config name")
    parser.add_argument("--run", type=str, default="train", help="run entry name")
    parser.add_argument("--runner", type=str, default=os.getenv("RUNNER", None), choices=["episode", "parallel"], help="runner type")
    parser.add_argument("--parallel-envs", type=int, default=None, help="number of parallel environments for the parallel runner")
    args = parser.parse_args()
    config = build_config(algo_name=args.algo, env_name=args.env_config)
    config["resume"] = args.resume
    config["checkpoint_path"] = args.checkpoint_path
    config["load_step"] = args.load_step
    config["exp_name"] = args.exp_name or config.get("exp_name", "")
    config["unique_token"] = args.unique_token or config.get("unique_token", "")
    config["run"] = args.run
    if args.agent_type is not None:
        config["agent_type"] = args.agent_type
    if args.runner is not None:
        config["runner"] = args.runner
    if args.parallel_envs is not None:
        config["parallel_envs"] = args.parallel_envs
    run(config)


if __name__ == "__main__":
    main()
