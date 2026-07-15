from pathlib import Path


def ensure_output_dir(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)


def resolve_output_path(out_arg: str, default_name: str = "eval_all.png") -> Path:
    out_path = Path(out_arg)
    if out_path.suffix.lower() in [".png", ".pdf", ".jpg", ".jpeg"]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return out_path
    out_path.mkdir(parents=True, exist_ok=True)
    return out_path / default_name
