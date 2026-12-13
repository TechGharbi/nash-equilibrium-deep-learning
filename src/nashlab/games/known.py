"""Jeux « existants » dont les équilibres sont connus analytiquement (exigence du sujet).

Familles :
  * coordination diagonale  A = B = diag(d), d_i > 0 : pour tout sous-ensemble non vide S,
        x = y avec x_i = (1/d_i) / sum_{k in S} (1/d_k)  (i in S)  -> 2^n - 1 équilibres.
  * stag hunt 2x2 : (S,S), (H,H) et l'équilibre mixte ((3/4,1/4), (3/4,1/4)).
  * zéro-somme cyclique (n impair) : équilibre uniforme (unicité vérifiée par énumération dans les tests).
  * les jeux classiques de classics.py (équilibres vérifiés à la main).
"""
import itertools
import numpy as np

from .classics import classic_games


def diag_coordination(d):
    """Retourne (A, B, équilibres) pour A = B = diag(d)."""
    d = np.asarray(d, float)
    n = len(d)
    eqs = []
    for r in range(1, n + 1):
        for S in itertools.combinations(range(n), r):
            v = np.zeros(n)
            v[list(S)] = (1.0 / d[list(S)]) / np.sum(1.0 / d[list(S)])
            eqs.append((v.copy(), v.copy()))
    return np.diag(d), np.diag(d).copy(), eqs


def stag_hunt():
    A = np.array([[4., 0.], [3., 3.]])
    B = A.T.copy()
    p = np.array([0.75, 0.25])
    return A, B, [(np.array([1., 0.]), np.array([1., 0.])), (np.array([0., 1.]), np.array([0., 1.])), (p, p.copy())]


def cyclic_zero_sum(n):
    """Zéro-somme circulant (n impair) : i bat les (n-1)/2 stratégies suivantes. Équilibre uniforme."""
    if n % 2 == 0:
        raise ValueError("n doit être impair")
    A = np.zeros((n, n))
    for i in range(n):
        for k in range(1, n):
            A[i, (i + k) % n] = 1.0 if k <= (n - 1) // 2 else -1.0
    u = np.full(n, 1.0 / n)
    return A, -A, [(u, u.copy())]


def known_games(rng, coord_sizes=(2, 3, 4, 5, 6), coord_draws=6):
    """Liste de dicts {name, A, B, equilibria, source} ; source : 'analytic' ou 'computed'."""
    out = []
    for name, (A, B, known) in classic_games().items():
        out.append(dict(name=name, A=A, B=B, equilibria=known, source="analytic" if known else "computed"))
    A, B, e = stag_hunt(); out.append(dict(name="stag_hunt", A=A, B=B, equilibria=e, source="analytic"))
    for n in (3, 5):
        A, B, e = cyclic_zero_sum(n); out.append(dict(name=f"cyclic_zero_sum_{n}", A=A, B=B, equilibria=e, source="analytic"))
    for n in coord_sizes:
        for k in range(coord_draws):
            A, B, e = diag_coordination(rng.uniform(1.0, 10.0, n))
            out.append(dict(name=f"diag_coordination_{n}_{k}", A=A, B=B, equilibria=e, source="analytic"))
    return out
