import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from MMIB.config import device, eval_episodes


def one_hot(a, dim, device=None):
    a = torch.as_tensor(a, dtype=torch.long, device=device)
    eye = torch.eye(dim, device=a.device)
    return eye[a]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, controller, learner, episode, global_step=None, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    state = {
        "episode": episode,
        "global_step": global_step,
        "controller": controller.checkpoint_state(),
        "learner": learner.checkpoint_state(),
    }
    if extra is not None:
        state["extra"] = extra

    torch.save(state, path)
    print(f"[Checkpoint] Saved to {path}")


def resolve_checkpoint_path(ckpt=None, checkpoint_path=None, load_step=0, filename="model.pt"):
    if ckpt:
        if os.path.isfile(ckpt):
            return ckpt
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt}")

    if not checkpoint_path:
        return None

    if os.path.isfile(checkpoint_path):
        return checkpoint_path
    if not os.path.isdir(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_path}")

    timesteps = []
    for name in os.listdir(checkpoint_path):
        full_name = os.path.join(checkpoint_path, name)
        if os.path.isdir(full_name) and name.isdigit():
            model_path = os.path.join(full_name, filename)
            if os.path.isfile(model_path):
                timesteps.append(int(name))

    if not timesteps:
        raise FileNotFoundError(
            f"No timestep checkpoints found in {checkpoint_path}. "
            f"Expected subdirectories like <step>/{filename}"
        )

    if load_step == 0:
        timestep_to_load = max(timesteps)
    else:
        timestep_to_load = min(timesteps, key=lambda step: abs(step - load_step))
    resolved = os.path.join(checkpoint_path, str(timestep_to_load), filename)
    print(f"[Checkpoint] Resolved checkpoint path: {resolved}")
    return resolved


def load_checkpoint(path, controller, learner, map_location=None):
    if map_location is None:
        map_location = device
    try:
        state = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        state = torch.load(path, map_location=map_location)

    controller_state = state.get("controller", state)
    learner_state = state.get("learner", state)
    controller.load_checkpoint_state(controller_state)
    learner.load_checkpoint_state(learner_state)

    print(f"[Checkpoint] Loaded from {path}, episode={state.get('episode', 'N/A')}")
    return {
        "episode": state.get("episode", None),
        "global_step": state.get("global_step", None),
        "extra": state.get("extra", None),
    }


