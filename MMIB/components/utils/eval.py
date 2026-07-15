import numpy as np
from MMIB.runners import EpisodeRunner


def _phase_log(enabled, message):
    if enabled:
        print(message, flush=True)


def evaluate_policy(
    env_eval,
    controller,
    num_episodes,
    seed=None,
    algo="mmib",
    stochastic=False,
    return_details=False,
    phase_debug=False,
    phase_prefix="eval",
):
    """
    Evaluation reuses the same runner path as training.
    By default it uses greedy actions; set `stochastic=True` to evaluate with sampling.
    """
    runner = EpisodeRunner(env_eval, controller, controller.act_dim, algo)
    total_reward = 0.0
    detail_sums = {}
    detail_count = 0
    for ep in range(num_episodes):
        _phase_log(
            phase_debug,
            f"[Phase:{phase_prefix}] episode {ep + 1}/{num_episodes} start stochastic={stochastic}",
        )
        output = runner.run(
            seed=(seed + ep) if seed is not None else None,
            test_mode=True,
            explore_override=stochastic,
            log_debug=False,
        )
        _phase_log(
            phase_debug,
            f"[Phase:{phase_prefix}] episode {ep + 1}/{num_episodes} done reward={output['episode_reward']:.3f}",
        )
        total_reward += output["episode_reward"]
        episode_metrics = output.get("episode_metrics") or {}
        if episode_metrics:
            detail_count += 1
            for key, value in episode_metrics.items():
                detail_sums[key] = detail_sums.get(key, 0.0) + float(value)

    avg_reward = total_reward / num_episodes
    _phase_log(
        phase_debug,
        f"[Phase:{phase_prefix}] aggregate done avg_reward={avg_reward:.3f} return_details={return_details}",
    )
    if not return_details:
        return avg_reward

    if detail_count == 0:
        return avg_reward, {}
    averaged_details = {
        key: value / detail_count
        for key, value in detail_sums.items()
    }
    return avg_reward, averaged_details
