"""Sauvegarde / chargement des shards (un fichier .npz par taille (m, n) et par palier)."""
import json
from pathlib import Path
import numpy as np

from .splits import SPLIT_NAMES


def shard_path(root, tier, m, n):
    return Path(root) / tier / f"{m}x{n}.npz"


def save_shard(root, tier, m, n, arrays):
    p = shard_path(root, tier, m, n)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    return p


def load_shard(root, tier, m, n, split=None):
    """Dict de tableaux ; `split` ('train'|'val'|'test') filtre les jeux."""
    with np.load(shard_path(root, tier, m, n), allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if split is not None:
        keep = d["split"] == SPLIT_NAMES.index(split)
        d = {k: v[keep] for k, v in d.items()}
    return d


def list_sizes(root, tier):
    """Tailles (m, n) disponibles pour un palier."""
    d = Path(root) / tier
    out = []
    for p in sorted(d.glob("*x*.npz")) if d.exists() else []:
        m, n = p.stem.split("x")
        out.append((int(m), int(n)))
    return sorted(out)


def write_manifest(root, manifest):
    Path(root).mkdir(parents=True, exist_ok=True)
    (Path(root) / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def read_manifest(root):
    return json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))
