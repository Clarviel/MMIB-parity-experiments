import os
from collections import defaultdict

import numpy as np

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    SummaryWriter = None

wandb = None
HAS_WANDB = False


class _NullSummaryWriter:
    def add_scalar(self, *args, **kwargs):
        return None

    def close(self):
        return None


class Logger:
    def __init__(self, log_dir, use_wandb=False, wandb_config=None):
        global wandb, HAS_WANDB
        os.makedirs(log_dir, exist_ok=True)
        if SummaryWriter is None:
            print("[WARN] tensorboard is not installed; scalar logging will stay in memory only.")
            self.writer = _NullSummaryWriter()
        else:
            self.writer = SummaryWriter(log_dir=log_dir)
        self.use_wandb = False
        self.data = defaultdict(list)
        self.stats = defaultdict(list)

        if use_wandb:
            try:
                import wandb as wandb_module
                wandb = wandb_module
                HAS_WANDB = True
            except ImportError:
                HAS_WANDB = False
        self.use_wandb = use_wandb and HAS_WANDB

        if self.use_wandb:
            if wandb_config is None:
                wandb_config = {}
            wandb.init(
                project=wandb_config.get("project", "marl"),
                name=wandb_config.get("run_name", None),
                config=wandb_config
            )

    def log_scalar(self, key, value, step):
        self.log_stat(key, value, step)

    def log_stat(self, key, value, step):
        # TensorBoard
        self.writer.add_scalar(key, value, step)
        # WandB
        if self.use_wandb:
            wandb.log({key: value, "step": step})
        self.data[key].append(float(value))
        self.stats[key].append((step, float(value)))

    def close(self):
        self.writer.close()
        if self.use_wandb:
            wandb.finish()

    def log(self, key, value):
        self.data[key].append(value)

    def print_recent_stats(self, window=5, keys=None, latest_keys=None, recent_data=None):
        if not self.stats and not recent_data:
            return
        parts = ["Recent Stats"]
        latest_keys = set(latest_keys or [])
        recent_data = recent_data or {}
        if keys is None:
            iter_keys = sorted(set(self.stats.keys()) | set(recent_data.keys()))
        else:
            iter_keys = [key for key in keys if key in self.stats or key in recent_data]
        for key in iter_keys:
            if key in recent_data and recent_data[key]:
                values = recent_data[key]
                if key in latest_keys:
                    value = values[-1]
                    parts.append(f"{key}: {value:.4f}")
                else:
                    parts.append(f"{key}: {np.mean(values[-window:]):.4f}")
                continue
            if key not in self.stats or not self.stats[key]:
                continue
            if key in latest_keys:
                value = self.stats[key][-1][1]
                parts.append(f"{key}: {value:.4f}")
            else:
                values = [item[1] for item in self.stats[key][-window:]]
                parts.append(f"{key}: {np.mean(values):.4f}")
        print(" | ".join(parts))

    def summary(self):
        print("\n=== Training Summary ===")
        for k, v in self.data.items():
            print(f"{k}: {sum(v)/len(v):.4f}")
