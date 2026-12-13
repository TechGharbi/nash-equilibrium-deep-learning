"""Chargement de la configuration YAML."""
from pathlib import Path
import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "default.yaml"


def load_config(path=None):
    """Lit le fichier YAML (par défaut config/default.yaml) et retourne un dict."""
    with open(path or DEFAULT_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)
