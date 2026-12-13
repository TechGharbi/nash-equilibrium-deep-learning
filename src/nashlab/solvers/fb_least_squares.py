"""Module 2 - Partie I : formulation sans support (P2) par Fischer-Burmeister.

Inconnues z = (x, y, u, v). Le système de complémentarité de l'équilibre de Nash est
    0 <= x_i  ⟂  u - (A y)_i >= 0 ,   0 <= y_j  ⟂  v - (B^T x)_j >= 0 ,   1^T x = 1 ,  1^T y = 1
et la fonction de Fischer-Burmeister psi(a, b) = a + b - sqrt(a^2 + b^2) vérifie
psi(a, b) = 0  <=>  a >= 0, b >= 0, ab = 0. On obtient un système carré de m+n+2 équations F(z) = 0,
résolu en minimisant Psi(z) = 1/2 ||F(z)||^2 (moindres carrés non linéaires, Levenberg-Marquardt
avec jacobien analytique). Psi = 0 <=> équilibre de Nash exact ; non convexe : plusieurs départs aléatoires.
"""
import time
import numpy as np
from scipy.optimize import least_squares

from ..core.equilibrium import make_equilibrium, unique_equilibria
from ..core.types import SolverResult
from ..games.normalize import normalize_game

_TINY = 1e-14


def fb_residual(z, A, B):
    """F(z) de dimension m+n+2."""
    m, n = A.shape
    x, y, u, v = z[:m], z[m:m + n], z[m + n], z[m + n + 1]
    a1, b1 = x, u - A @ y
    a2, b2 = y, v - B.T @ x
    psi = lambda a, b: a + b - np.sqrt(a * a + b * b)
    return np.concatenate([psi(a1, b1), psi(a2, b2), [x.sum() - 1.0, y.sum() - 1.0]])


def fb_jacobian(z, A, B):
    """Jacobien analytique de F (carré, (m+n+2) x (m+n+2))."""
    m, n = A.shape
    x, y, u, v = z[:m], z[m:m + n], z[m + n], z[m + n + 1]
    a1, b1, a2, b2 = x, u - A @ y, y, v - B.T @ x
    r1 = np.maximum(np.sqrt(a1 * a1 + b1 * b1), _TINY)
    r2 = np.maximum(np.sqrt(a2 * a2 + b2 * b2), _TINY)
    da1, db1 = 1 - a1 / r1, 1 - b1 / r1
    da2, db2 = 1 - a2 / r2, 1 - b2 / r2
    J = np.zeros((m + n + 2, m + n + 2))
    J[:m, :m] = np.diag(da1)
    J[:m, m:m + n] = -db1[:, None] * A
    J[:m, m + n] = db1
    J[m:m + n, m:m + n] = np.diag(da2)
    J[m:m + n, :m] = -db2[:, None] * B.T
    J[m:m + n, m + n + 1] = db2
    J[m + n, :m] = 1.0
    J[m + n + 1, m:m + n] = 1.0
    return J


def fischer_burmeister(A, B, n_starts=30, seed=0, residual_tol=1e-10, gap_tol=1e-7, dedupe_tol=1e-6,
                       stop_at_first=False):
    """Multi-départs (Dirichlet) ; retourne les équilibres distincts trouvés (SolverResult).

    stats["n_success"] / stats["n_starts"] mesure la fiabilité (la méthode est non convexe).
    stop_at_first=True : s'arrête au premier équilibre vérifié (mesure du temps pour UN équilibre).
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    m, n = A.shape
    An, Bn = normalize_game(A, B)
    rng = np.random.default_rng(seed)
    t0, found, ok = time.perf_counter(), [], 0
    for _ in range(n_starts):
        x0, y0 = rng.dirichlet(np.ones(m)), rng.dirichlet(np.ones(n))
        z0 = np.concatenate([x0, y0, [np.max(An @ y0)], [np.max(Bn.T @ x0)]])
        sol = least_squares(fb_residual, z0, jac=fb_jacobian, args=(An, Bn), method="lm",
                            xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200 * (m + n + 2))
        if np.linalg.norm(sol.fun) > residual_tol:
            continue                                                  # minimum local : rejeté
        x, y = sol.x[:m], sol.x[m:m + n]
        if x.min() < -1e-8 or y.min() < -1e-8:
            continue
        eq = make_equilibrium(A, B, x, y)
        if eq.gap <= gap_tol:
            ok += 1
            found.append(eq)
            if stop_at_first:
                break
    return SolverResult(unique_equilibria(found, dedupe_tol),
                        {"method": "fischer_burmeister", "n_starts": n_starts, "n_success": ok,
                         "time_s": time.perf_counter() - t0})
