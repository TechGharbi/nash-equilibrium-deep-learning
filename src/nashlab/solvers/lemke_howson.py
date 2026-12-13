"""Module 2 - référence : Lemke-Howson en virgule flottante (tableau de pivotage complémentaire).

Formulation de von Stengel : gains décalés > 0, P = {x >= 0 : B^T x <= 1}, Q = {y >= 0 : A y <= 1}.
Variables : x (m), y (n), r (n, écarts de P), s (m, écarts de Q). Étiquettes : x_i, s_i -> i ;
y_j, r_j -> m + j. Départ (0, 0) complètement étiqueté ; on abandonne une étiquette k et on pivote
jusqu'à ce qu'elle réapparaisse. Règle du ratio lexicographique (robuste aux jeux dégénérés).
Une version à arithmétique rationnelle exacte existe dans le devoir maison (lemke_howson.py).
"""
import time
import numpy as np

from ..core.equilibrium import make_equilibrium, unique_equilibria
from ..core.types import SolverResult

_LEX_TOL = 1e-12


def lemke_howson(A, B, label=0, max_pivots=100000):
    """Un équilibre (Equilibrium) obtenu en abandonnant l'étiquette `label` (0..m+n-1)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    m, n = A.shape
    shift = 1.0 - min(A.min(), B.min())
    Ap, Bp = A + shift, B + shift
    rows, N = n + m, 2 * (m + n)
    tab = np.zeros((rows, N + 1))
    tab[:n, :m] = Bp.T
    tab[:n, m + n:m + 2 * n] = np.eye(n)
    tab[n:, m:m + n] = Ap
    tab[n:, m + 2 * n:N] = np.eye(m)
    tab[:, N] = 1.0
    basis = list(range(m + n, m + n + rows))
    inv_cols = list(range(m + n, m + n + rows))              # colonnes de B^{-1} (base initiale)

    def lab(v):
        return v if v < m + n else (v - n if v < m + 2 * n else v - (m + 2 * n))

    def comp(v):
        if v < m: return m + 2 * n + v
        if v < m + n: return v + n
        if v < m + 2 * n: return v - n
        return v - (m + 2 * n)

    enter = label
    for _ in range(max_pivots):
        col = tab[:, enter]
        cands = np.flatnonzero(col > 1e-12)
        if cands.size == 0:
            raise RuntimeError("rayon non borné")
        best = cands[0]
        keyb = np.r_[tab[best, N], tab[best, inv_cols]] / col[best]
        for r in cands[1:]:
            key = np.r_[tab[r, N], tab[r, inv_cols]] / col[r]
            d = key - keyb
            nz = np.flatnonzero(np.abs(d) > _LEX_TOL)
            if nz.size and d[nz[0]] < 0:
                best, keyb = r, key
        tab[best] /= tab[best, enter]
        for r in range(rows):
            if r != best and tab[r, enter] != 0.0:
                tab[r] -= tab[r, enter] * tab[best]
        leave, basis[best] = basis[best], enter
        if lab(leave) == label:
            break
        enter = comp(leave)
    else:
        raise RuntimeError("nombre maximal de pivots atteint")
    x, y = np.zeros(m), np.zeros(n)
    for r, v in enumerate(basis):
        if v < m: x[v] = tab[r, N]
        elif v < m + n: y[v - m] = tab[r, N]
    return make_equilibrium(A, B, x / x.sum(), y / y.sum())


def lemke_howson_all_labels(A, B, dedupe_tol=1e-6):
    """Lance LH pour chaque étiquette ; retourne les équilibres distincts (pas forcément tous)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    m, n = A.shape
    t0 = time.perf_counter()
    eqs = [lemke_howson(A, B, k) for k in range(m + n)]
    return SolverResult(unique_equilibria(eqs, dedupe_tol),
                        {"method": "lemke_howson", "time_s": time.perf_counter() - t0})
