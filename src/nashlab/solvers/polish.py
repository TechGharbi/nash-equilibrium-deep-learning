"""Tentative de « tirer » un profil prédit vers un équilibre EXACT (adaptation d'une idée de la thèse :
raffinement d'une prédiction par un solveur, §3.5.5 p.51-52 ; l'algorithme ci-dessous est le nôtre).

Idée : un réseau prédit des probabilités ; les plus grandes indiquent probablement le support de l'équilibre.
Pour chaque taille de support k, on prend les k plus grandes probabilités de chaque joueur, on résout le
système d'indifférence EXACT (algèbre linéaire) et on VÉRIFIE (probabilités >= 0, conditions hors support,
écart de Nash). On garde le candidat valide le plus proche de la prédiction. Si aucun n'est valide, on
retourne None : une prédiction non polie n'est JAMAIS présentée comme un équilibre exact.
"""
import numpy as np

from ..core.equilibrium import nash_gap
from ..games.normalize import normalize_game


def _solve_support(An, Bn, I, J, tol):
    """Solution (x, y) du système d'indifférence sur (I, J) (|I| = |J|), ou None."""
    k = len(I)
    My = np.zeros((k + 1, k + 1)); My[:k, :k] = An[np.ix_(I, J)]; My[:k, k] = -1.0; My[k, :k] = 1.0
    Mx = np.zeros((k + 1, k + 1)); Mx[:k, :k] = Bn[np.ix_(I, J)].T; Mx[:k, k] = -1.0; Mx[k, :k] = 1.0
    rhs = np.zeros(k + 1); rhs[k] = 1.0
    try:
        zy, zx = np.linalg.solve(My, rhs), np.linalg.solve(Mx, rhs)
    except np.linalg.LinAlgError:
        return None
    if zy[:k].min() < -tol or zx[:k].min() < -tol:
        return None
    x = np.zeros(An.shape[0]); y = np.zeros(An.shape[1])
    x[I], y[J] = np.clip(zx[:k], 0, None), np.clip(zy[:k], 0, None)
    return x / x.sum(), y / y.sum()


def polish(A, B, x_pred, y_pred, gap_tol=1e-9, prob_tol=1e-9):
    """Retourne (x, y) équilibre exact vérifié (écart normalisé <= gap_tol) ou None si échec."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    An, Bn = normalize_game(A, B)
    ox, oy = np.argsort(-x_pred), np.argsort(-y_pred)            # indices par probabilité décroissante
    best, best_dist = None, np.inf
    for k in range(1, min(len(x_pred), len(y_pred)) + 1):
        I, J = np.sort(ox[:k]), np.sort(oy[:k])
        sol = _solve_support(An, Bn, I, J, prob_tol)
        if sol is None:
            continue
        x, y = sol
        if nash_gap(A, B, x, y, normalized=True) > gap_tol:      # vérification finale (hors support inclus)
            continue
        dist = max(0.5 * np.abs(x - x_pred).sum(), 0.5 * np.abs(y - y_pred).sum())
        if dist < best_dist:
            best, best_dist = (x, y), dist
    return best
