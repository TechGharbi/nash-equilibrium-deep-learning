"""Façade des solveurs : find_equilibria(A, B, method=...)."""
from .support_enum import support_enumeration, count_supports
from .fb_least_squares import fischer_burmeister
from .lemke_howson import lemke_howson, lemke_howson_all_labels
from ..core.types import SolverResult

METHODS = ("support", "fb", "lh")


def find_equilibria(A, B, method="support", **kwargs):
    """method : 'support' (tous les équilibres, petits jeux), 'fb' (sans support), 'lh' (référence)."""
    if method == "support":
        return support_enumeration(A, B, **kwargs)
    if method == "fb":
        return fischer_burmeister(A, B, **kwargs)
    if method == "lh":
        return lemke_howson_all_labels(A, B, **kwargs)
    raise ValueError(f"méthode inconnue : {method} (choix : {METHODS})")


def solve_robust(A, B, n_starts=30, seed=0):
    """Un équilibre garanti : Fischer-Burmeister d'abord, Lemke-Howson en repli si FB échoue.

    stats["provenance"] vaut "fb" ou "lh" : on sait toujours QUEL solveur a produit la solution
    (utile pour la génération de données, Phase 3).
    """
    res = fischer_burmeister(A, B, n_starts=n_starts, seed=seed)
    if res.equilibria:
        res.stats["provenance"] = "fb"
        return res
    return SolverResult([lemke_howson(A, B, 0)], {"method": "robust", "provenance": "lh",
                                                   "fb_failed_starts": n_starts})
