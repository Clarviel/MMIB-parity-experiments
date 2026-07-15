from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tensorboard.backend.event_processing import event_accumulator


def find_event_files(log_dir: Path) -> List[Path]:
    return sorted(log_dir.glob("events.*"))


def load_scalar_series(
    log_dir: Path, tag: str
) -> Tuple[Optional[List[int]], Optional[List[float]]]:
    event_files = find_event_files(log_dir)
    if not event_files:
        return None, None

    step_to_val: Dict[int, float] = {}

    for event_file in event_files:
        try:
            accumulator = event_accumulator.EventAccumulator(
                str(event_file),
                size_guidance={event_accumulator.SCALARS: 0},
            )
            accumulator.Reload()
        except Exception as exc:
            print(f"[WARN] failed to read {event_file}: {exc}")
            continue

        if tag not in accumulator.Tags().get("scalars", []):
            continue

        try:
            events = accumulator.Scalars(tag)
        except Exception as exc:
            print(f"[WARN] failed to extract tag '{tag}' from {event_file}: {exc}")
            continue

        for event in events:
            step_to_val[int(event.step)] = float(event.value)

    if not step_to_val:
        return None, None

    steps = sorted(step_to_val.keys())
    values = [step_to_val[step] for step in steps]
    return steps, values
