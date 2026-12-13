"""Accès aux données pour l'entraînement : normalisation, lots par taille, augmentation par permutation.

Les tenseurs de tailles différentes ne s'empilent pas : on fait des lots à l'intérieur d'une même taille
(m, n) (comme l'Algorithme 1 de la thèse, p.40). Le tirage de la taille se fait au niveau supérieur.
"""
import numpy as np


def normalize_batch(A, B):
    """Min-max par jeu et par joueur (équilibres inchangés). A, B : (N, m, n) -> valeurs dans [0, 1]."""
    def mm(M):
        lo = M.min(axis=(1, 2), keepdims=True)
        hi = M.max(axis=(1, 2), keepdims=True)
        return (M - lo) / np.where(hi > lo, hi - lo, 1.0)
    return mm(A), mm(B)


def permute_batch(batch, rng):
    """Permute aléatoirement les stratégies de chaque jeu ; les équilibres suivent la permutation.

    A'[a, b] = A[p[a], q[b]]  =>  x'_a = x_{p[a]},  y'_b = y_{q[b]}.
    """
    A, B = batch["A"], batch["B"]
    N, m, n = A.shape
    p = np.argsort(rng.random((N, m)), axis=1)
    q = np.argsort(rng.random((N, n)), axis=1)
    perm = lambda M: np.take_along_axis(np.take_along_axis(M, p[:, :, None], 1), q[:, None, :], 2)
    out = dict(batch)
    out["A"], out["B"] = perm(A), perm(B)
    out["eq_x"] = np.take_along_axis(batch["eq_x"], p[:, None, :], 2)
    out["eq_y"] = np.take_along_axis(batch["eq_y"], q[:, None, :], 2)
    return out


def iter_batches(bucket, batch_size, rng=None, shuffle=True, augment=False, normalize=True):
    """Itère sur un shard chargé (dict de tableaux) par lots de même taille."""
    N = len(bucket["A"])
    idx = np.arange(N)
    if shuffle:
        (rng or np.random.default_rng()).shuffle(idx)
    for s in range(0, N, batch_size):
        sel = idx[s:s + batch_size]
        batch = {k: bucket[k][sel] for k in ("A", "B", "eq_x", "eq_y", "eq_mask", "n_eq", "complete", "dist_id")}
        if augment:
            batch = permute_batch(batch, rng or np.random.default_rng())
        if normalize:
            batch["A"], batch["B"] = normalize_batch(batch["A"], batch["B"])
        yield batch
