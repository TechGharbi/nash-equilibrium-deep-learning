"""Module 1 - générateur de jeux bimatrices (A, B) de taille (m, n).

Distributions disponibles (registre DISTRIBUTIONS) :
  uniform, normal, poisson, integer   : A et B indépendants, éléments i.i.d.
  zero_sum                            : B = -A
  coordination                        : B = A (jeu à gains communs)
  covariant                           : corr(A_ij, B_ij) = rho
Les paramètres par défaut viennent de config/default.yaml (aucune valeur codée en dur).
"""
import numpy as np

from ..config import load_config


def _rng(seed_or_rng):
    return seed_or_rng if isinstance(seed_or_rng, np.random.Generator) else np.random.default_rng(seed_or_rng)


def _uniform(m, n, rng, p):
    return rng.uniform(p["low"], p["high"], (m, n)), rng.uniform(p["low"], p["high"], (m, n))


def _normal(m, n, rng, p):
    return rng.normal(p["mean"], p["std"], (m, n)), rng.normal(p["mean"], p["std"], (m, n))


def _poisson(m, n, rng, p):
    return rng.poisson(p["lam"], (m, n)).astype(float), rng.poisson(p["lam"], (m, n)).astype(float)


def _integer(m, n, rng, p):
    return (rng.integers(p["low"], p["high"] + 1, (m, n)).astype(float),
            rng.integers(p["low"], p["high"] + 1, (m, n)).astype(float))


def _zero_sum(m, n, rng, p):
    A = rng.uniform(p["low"], p["high"], (m, n))
    return A, -A


def _coordination(m, n, rng, p):
    A = rng.uniform(p["low"], p["high"], (m, n))
    return A, A.copy()


def _covariant(m, n, rng, p):
    rho = p["rho"]
    A, Z = rng.standard_normal((m, n)), rng.standard_normal((m, n))
    return A, rho * A + np.sqrt(1.0 - rho ** 2) * Z


DISTRIBUTIONS = {"uniform": _uniform, "normal": _normal, "poisson": _poisson, "integer": _integer,
                 "zero_sum": _zero_sum, "coordination": _coordination, "covariant": _covariant}
_PARAM_SOURCE = {"zero_sum": "uniform", "coordination": "uniform"}


def default_params(distribution, config=None):
    """Paramètres par défaut d'une distribution, lus dans la configuration."""
    cfg = (config or load_config())["generator"]
    return dict(cfg[_PARAM_SOURCE.get(distribution, distribution)])


def generate_game(m, n, distribution="uniform", seed=None, params=None):
    """Génère un jeu (A, B) de forme (m, n). `seed` : entier ou numpy Generator."""
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"distribution inconnue : {distribution} (choix : {sorted(DISTRIBUTIONS)})")
    if m < 1 or n < 1:
        raise ValueError("m et n doivent être >= 1")
    p = {**default_params(distribution), **(params or {})}
    return DISTRIBUTIONS[distribution](m, n, _rng(seed), p)


def generate_batch(count, m, n, distribution="uniform", seed=None, params=None):
    """Liste de `count` jeux indépendants (reproductible via `seed`)."""
    rng = _rng(seed)
    return [generate_game(m, n, distribution, rng, params) for _ in range(count)]
