"""Module 5 (socle) : prédiction et métriques en float64, indépendantes de PyTorch pour le calcul des écarts.

  gap          écart de Nash normalisé (0 <=> équilibre exact) ; MÉTRIQUE PRINCIPALE, valable même si le jeu
               a plusieurs équilibres
  tv_closest   distance de variation totale au plus proche équilibre CONNU, max sur les deux joueurs
               (n'a de sens complet que si la liste d'équilibres est complète)
"""
import numpy as np
import torch

from ..data.batching import normalize_batch


def batch_gaps(A, B, x, y):
    """Écart de Nash par jeu pour des jeux NORMALISÉS (N,m,n) et profils (N,m), (N,n), en float64."""
    u1, u2 = np.einsum("bmn,bn->bm", A, y), np.einsum("bmn,bm->bn", B, x)
    g1, g2 = u1.max(1) - (x * u1).sum(1), u2.max(1) - (y * u2).sum(1)
    return np.maximum(g1, g2)


def tv_closest(x, y, eq_x, eq_y, eq_mask):
    """min_k max(TV(x, x*_k), TV(y, y*_k)) ; TV = demi-norme L1."""
    tx = 0.5 * np.abs(eq_x - x[:, None, :]).sum(-1)
    ty = 0.5 * np.abs(eq_y - y[:, None, :]).sum(-1)
    d = np.where(eq_mask, np.maximum(tx, ty), np.inf)
    return d.min(axis=1)


@torch.no_grad()
def predict_batch(model, A, B, device="cpu", batch_size=512):
    """A, B bruts (N,m,n) numpy -> (x, y) float64 (normalisation min-max interne)."""
    model.eval()
    An, Bn = normalize_batch(np.asarray(A, float), np.asarray(B, float))
    xs, ys = [], []
    for s in range(0, len(An), batch_size):
        a = torch.as_tensor(An[s:s + batch_size], dtype=torch.float32, device=device)
        b = torch.as_tensor(Bn[s:s + batch_size], dtype=torch.float32, device=device)
        px, py = model.probabilities(a, b)
        xs.append(px.double().cpu().numpy()); ys.append(py.double().cpu().numpy())
    x, y = np.concatenate(xs), np.concatenate(ys)
    return x / x.sum(1, keepdims=True), y / y.sum(1, keepdims=True)


def predict_game(model, A, B, device="cpu"):
    """Prédiction pour un seul jeu (matrices brutes m x n) : retourne (x, y)."""
    x, y = predict_batch(model, np.asarray(A, float)[None], np.asarray(B, float)[None], device)
    return x[0], y[0]


def evaluate_shard(model, shard, device="cpu"):
    """Métriques par jeu pour un shard chargé : dict de tableaux (gap, tv_closest, ...)."""
    x, y = predict_batch(model, shard["A"], shard["B"], device)
    An, Bn = normalize_batch(shard["A"], shard["B"])
    return dict(gap=batch_gaps(An, Bn, x, y),
                tv_closest=tv_closest(x, y, shard["eq_x"], shard["eq_y"], shard["eq_mask"]),
                complete=shard["complete"], x=x, y=y)


def uniform_baseline_gap(shard):
    """Écart de Nash du profil uniforme (borne de référence : un modèle utile doit faire bien mieux)."""
    An, Bn = normalize_batch(shard["A"], shard["B"])
    N, m, n = An.shape
    return batch_gaps(An, Bn, np.full((N, m), 1.0 / m), np.full((N, n), 1.0 / n))


def summarize(per_game, thresholds=(1e-2, 5e-2)):
    """Résumé statistique d'un vecteur d'écarts."""
    g = per_game["gap"]
    out = dict(games=len(g), gap_mean=float(g.mean()), gap_median=float(np.median(g)),
               gap_p95=float(np.quantile(g, 0.95)), gap_max=float(g.max()))
    for t in thresholds:
        out[f"frac_gap<{t:g}"] = float((g < t).mean())
    c = per_game["complete"]
    out["tv_closest_mean(complete)"] = float(per_game["tv_closest"][c].mean()) if c.any() else float("nan")
    return out
