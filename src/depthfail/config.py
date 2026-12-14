"""Load the single YAML config."""
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def load_config(path=None):
    path = Path(path) if path else REPO / "configs" / "default.yaml"
    with open(path) as f:
        return yaml.safe_load(f)
