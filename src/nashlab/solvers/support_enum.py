"""Module 2 - Partie I : indifférence au support résolue par optimisation (P1).

Pour un support (I, J) on pose  y_J >= 0, x_I >= 0 et on résout, par moindres carrés
sous bornes (scipy.optimize.lsq_linear, méthode BVLS = optimisation convexe exacte) :

    côté J2 (inconnues y_J, u) :  A[I,J] y_J - u 1 = 0 ,  1^T y_J = 1
    côté J1 (inconnues x_I, v) :  B[I,J]^T x_I - v 1 = 0 ,  1^T x_I = 1

Résidu ~ 0  =>  le système d'indifférence est satisfait avec des probabilités >= 0.
On vérifie ensuite les conditions HORS support :  (A y)_i <= u (i hors I), (B^T x)_j <= v (j hors J).

Modes de supports : "equal" (|I| = |J| = k : suffisant pour un jeu non dégénéré, il y a
C(m+n, m) - 1 supports) ou "all" ((2^m - 1)(2^n - 1) supports, nécessaire pour les jeux dégénérés).
"""
import itertools
import math
import time
import numpy as np
from scipy.optimize import lsq_linear

from ..core.equilibrium import make_equilibrium, unique_equilibria
from ..core.types import SolverResult
from ..games.normalize import normalize_game


def count_supports(m, n, mode="equal"):
    """Nombre de couples de supports (I, J) que l'énumération doit tester."""
    return math.comb(m + n, m) - 1 if mode == "equal" else (2 ** m - 1) * (2 ** n - 1)


def _side_system(P):
    """Système [P, -1; 1^T, 0] (p, w) = (0, 1) pour un bloc de gains P de forme (r, c)."""
    r, c = P.shape
    M = np.zeros((r + 1, c + 1))
    M[:r, :c], M[:r, c], M[r, :c] = P, -1.0, 1.0
    b = np.zeros(r + 1); b[r] = 1.0
    return M, b


def _solve_side(P, method, res_tol):
    """Résout un côté. Retourne (p, w) avec p >= 0, sum p = 1, ou None si pas de solution."""
    M, b = _side_system(P)
    c = P.shape[1]
    if method == "bvls":
        lb = np.r_[np.zeros(c), -np.inf]
        z = lsq_linear(M, b, bounds=(lb, np.full(c + 1, np.inf)), method="bvls", tol=1e-12).x
    elif method == "direct":
        if M.shape[0] == M.shape[1]:
            try:
                z = np.linalg.solve(M, b)
            except np.linalg.LinAlgError:
                return None
        else:
            z = np.linalg.lstsq(M, b, rcond=None)[0]
        if z[:c].min() < -res_tol:
            return None
    else:
        raise ValueError("method doit valoir 'bvls' ou 'direct'")
    if np.linalg.norm(M @ z - b) > res_tol:
        return None
    return np.clip(z[:c], 0.0, None), float(z[c])


def _iter_supports(m, n, mode):
    if mode == "equal":
        for k in range(1, min(m, n) + 1):
            for I in itertools.combinations(range(m), k):
                for J in itertools.combinations(range(n), k):
                    yield I, J
    elif mode == "all":
        rows = [I for k in range(1, m + 1) for I in itertools.combinations(range(m), k)]
        cols = [J for k in range(1, n + 1) for J in itertools.combinations(range(n), k)]
        for I in rows:
            for J in cols:
                yield I, J
    else:
        raise ValueError("mode doit valoir 'equal' ou 'all'")


def support_enumeration(A, B, mode="equal", method="bvls", res_tol=1e-9, oos_tol=1e-9,
                        gap_tol=1e-7, dedupe_tol=1e-6, max_supports=2_000_000):
    """Énumère les supports et retourne TOUS les équilibres trouvés (SolverResult).

    Le jeu est normalisé en interne dans [0,1] (mêmes équilibres) pour que les tolérances
    soient comparables d'un jeu à l'autre ; les écarts reportés sont ceux du jeu fourni.
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    m, n = A.shape
    total = count_supports(m, n, mode)
    if total > max_supports:
        raise ValueError(f"{total} supports à tester (> max_supports={max_supports}) : "
                         "utilisez la méthode Fischer-Burmeister ou Lemke-Howson pour ce jeu")
    An, Bn = normalize_game(A, B)
    t0 = time.perf_counter()
    found, tested = [], 0
    for I, J in _iter_supports(m, n, mode):
        tested += 1
        Il, Jl = list(I), list(J)
        sol_y = _solve_side(An[np.ix_(Il, Jl)], method, res_tol)          # (y_J, u)
        if sol_y is None:
            continue
        yJ, u = sol_y
        y = np.zeros(n); y[Jl] = yJ
        gains1 = An @ y                                                  # gains purs de J1
        out_i = np.setdiff1d(np.arange(m), Il)
        if out_i.size and np.any(gains1[out_i] > u + oos_tol):           # hors support J1
            continue
        sol_x = _solve_side(Bn[np.ix_(Il, Jl)].T, method, res_tol)       # (x_I, v)
        if sol_x is None:
            continue
        xI, v = sol_x
        x = np.zeros(m); x[Il] = xI
        gains2 = Bn.T @ x
        out_j = np.setdiff1d(np.arange(n), Jl)
        if out_j.size and np.any(gains2[out_j] > v + oos_tol):           # hors support J2
            continue
        eq = make_equilibrium(A, B, x, y)
        if eq.gap <= gap_tol:                                            # vérification finale
            found.append(eq)
    eqs = unique_equilibria(found, dedupe_tol)
    return SolverResult(eqs, {"method": f"support_enum[{mode},{method}]", "supports_tested": tested,
                              "time_s": time.perf_counter() - t0})
