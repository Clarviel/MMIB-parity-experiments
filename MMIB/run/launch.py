import argparse
import datetime
import itertools
import os
import subprocess
import sys
import time


def _build_command(algo, env_config, seed, exp_name="", unique_token=""):
    return [
        sys.executable,
        "MMIB/main.py",
        "--group",
        "run",
        "--entry",
        "train",
        "--algo",
        algo,
        "--env-config",
        env_config,
        "--exp-name",
        exp_name,
        "--unique-token",
        unique_token,
    ], seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algos", nargs="+", default=["mmib", "commnet", "indep"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--env-config", type=str, default="simple_spread")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--gpus", nargs="*", default=None, help="Optional CUDA device ids to round-robin.")
    parser.add_argument("--exp-name", type=str, default="", help="base experiment name shared across launched jobs")
    args = parser.parse_args()

    jobs = list(itertools.product(args.algos, args.seeds))
    running = []
    launch_token = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    base_exp_name = args.exp_name or args.env_config

    while jobs or running:
        while jobs and len(running) < args.max_workers:
            algo, seed = jobs.pop(0)
            exp_name = f"{base_exp_name}_{algo}_{args.env_config}"
            unique_token = f"{exp_name}__seed_{seed}__{launch_token}"
            command, job_seed = _build_command(algo, args.env_config, seed, exp_name=exp_name, unique_token=unique_token)
            env = os.environ.copy()
            env["SEED"] = str(job_seed)
            env["ALGO"] = algo
            env["ENV_CONFIG"] = args.env_config
            env["EXP_NAME"] = exp_name
            env["UNIQUE_TOKEN"] = unique_token
            if args.gpus:
                gpu_id = args.gpus[len(running) % len(args.gpus)]
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            print(f"[LAUNCH] algo={algo} seed={seed} token={unique_token}")
            process = subprocess.Popen(command, env=env)
            running.append((algo, seed, unique_token, process))

        next_running = []
        for algo, seed, unique_token, process in running:
            return_code = process.poll()
            if return_code is None:
                next_running.append((algo, seed, unique_token, process))
                continue
            status = "OK" if return_code == 0 else f"FAIL({return_code})"
            print(f"[DONE] algo={algo} seed={seed} token={unique_token} status={status}")
        running = next_running
        if jobs or running:
            time.sleep(1.0)


if __name__ == "__main__":
    main()
