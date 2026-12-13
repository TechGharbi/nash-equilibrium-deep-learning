"""Lots PyTorch par taille (m, n) : les tenseurs de tailles différentes ne s'empilent pas, on mélange donc
l'ORDRE des lots de toutes les tailles (même principe que l'Algorithme 1 de la thèse, p.40)."""
import numpy as np
import torch

from .batching import normalize_batch, permute_batch
from .storage import list_sizes, load_shard

_KEYS = ("A", "B", "eq_x", "eq_y", "eq_mask", "complete", "n_eq")


class BucketedDataset:
    def __init__(self, root, tier, split, sizes=None):
        self.buckets = {}
        for (m, n) in list_sizes(root, tier):
            if sizes is not None and (m, n) not in sizes:
                continue
            d = load_shard(root, tier, m, n, split=split)
            if len(d["A"]):
                self.buckets[(m, n)] = d

    def __len__(self):
        return sum(len(d["A"]) for d in self.buckets.values())

    def batches(self, batch_size, rng=None, shuffle=True, augment=False, device="cpu"):
        """Itère (taille, dict de tenseurs). Gains normalisés min-max ; permutations optionnelles."""
        rng = rng or np.random.default_rng()
        plan = []
        for key, d in self.buckets.items():
            idx = rng.permutation(len(d["A"])) if shuffle else np.arange(len(d["A"]))
            plan += [(key, idx[s:s + batch_size]) for s in range(0, len(idx), batch_size)]
        if shuffle:
            plan = [plan[i] for i in rng.permutation(len(plan))]
        for key, idx in plan:
            d = self.buckets[key]
            b = {k: d[k][idx] for k in _KEYS}
            if augment:
                b = permute_batch(b, rng)
            b["A"], b["B"] = normalize_batch(b["A"], b["B"])
            out = {k: torch.as_tensor(b[k], dtype=torch.float32, device=device) for k in ("A", "B", "eq_x", "eq_y")}
            out["eq_mask"] = torch.as_tensor(b["eq_mask"], device=device)
            out["complete"] = torch.as_tensor(b["complete"], device=device)
            yield key, out
