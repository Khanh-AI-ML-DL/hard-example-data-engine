"""Tiện ích dùng chung cho train / eval."""
from __future__ import annotations

import subprocess
from pathlib import Path

import yaml


def load_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def write_data_yaml(real_yaml: str | Path, out: str | Path, data_root: str | Path | None) -> Path:
    """Sao chép data.yaml và đổi `path` sang thư mục dữ liệu thực tế (Mac khác Colab)."""
    cfg = load_yaml(real_yaml)
    if data_root:
        cfg["path"] = str(Path(data_root).absolute())  # không resolve() để giữ symlink
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def pick_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"
