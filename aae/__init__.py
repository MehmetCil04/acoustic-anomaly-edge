"""acoustic-anomaly-edge: machine sound anomaly detection for microcontrollers."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    """Read config.yaml (or the given file) into a dict."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
