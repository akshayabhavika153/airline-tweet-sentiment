"""Configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REQUIRED_SECTIONS = ("data", "model", "train")


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load a YAML config file and check that the required sections exist."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    missing = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing:
        raise ValueError(f"Config is missing section(s): {missing}")
    return config
