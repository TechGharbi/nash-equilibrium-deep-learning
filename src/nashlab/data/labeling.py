"""Étiquetage d'un jeu : calcul des équilibres de référence et des indicateurs de fiabilité.

Un jeu peut avoir PLUSIEURS équilibres : on stocke la liste (pas un seul « équilibre vrai »).
  complete   : la liste est exhaustive (énumération complète, jeu non dégénéré, rien tronqué).
  degenerate : un équilibre a plus de meilleures réponses pures que la taille de son support
               (alors l'ensemble des équilibres peut être infini : la liste n'est pas exhaustive).
"""
from dataclasses import dataclass
import numpy as np

from ..core.equilibrium import payoff_range, unique_equilibria
from ..solvers import support_enumeration, lemke_howson, count_supports

PROVENANCE = ("support_enum", "fb", "lh", "analytic")
SUPPORT_ENUM, FB, LH, ANALYTIC = range(4)


@dataclass
class LabeledGame:
    equilibria: list
    complete: bool
    degenerate: bool
    provenance: int


def best_response_counts(A, B, x, y, rel_tol=1e-9):
    """Nombre de meilleures réponses pures de J1 face à y, et de J2 face à x."""
    u1, u2 = A @ y, B.T @ x
    return (int(np.sum(u1 >= u1.max() - rel_tol * payoff_range(A))),
            int(np.sum(u2 >= u2.max() - rel_tol * payoff_range(B))))


def is_degenerate(A, B, eqs):
    for e in eqs:
        b1, b2 = best_response_counts(A, B, e.x, e.y)
        if b1 > len(e.support_x) or b2 > len(e.support_y):
            return True
    return False


def sort_equilibria(eqs):
    """Ordre déterministe : taille de support, supports, puis valeurs."""
    return sorted(eqs, key=lambda e: (len(e.support_x), e.support_x, e.support_y,
                                      tuple(np.round(e.x, 9)), tuple(np.round(e.y, 9))))


def lh_label_subset(m, n, n_large):
    """Toutes les étiquettes si m+n <= 20, sinon `n_large` étiquettes régulièrement espacées."""
    total = m + n
    if total <= 20:
        return list(range(total))
    return sorted(set(np.linspace(0, total - 1, n_large).astype(int).tolist()))


def label_game(A, B, ds_cfg):
    """Retourne un LabeledGame (voir module)."""
    m, n = A.shape
    enumerated = count_supports(m, n, "equal") <= ds_cfg["complete_enumeration_max_supports"]
    if enumerated:
        eqs, prov = support_enumeration(A, B, method="direct").equilibria, SUPPORT_ENUM
    else:
        eqs, prov = [], LH
        for k in lh_label_subset(m, n, ds_cfg["lh_labels_large"]):
            try:
                eqs.append(lemke_howson(A, B, k))
            except RuntimeError:
                continue
        eqs = unique_equilibria(eqs)
    if not eqs:                                             # filet de sécurité (jeu dégénéré)
        eqs, prov, enumerated = [lemke_howson(A, B, 0)], LH, False
    degenerate = is_degenerate(A, B, eqs)
    eqs = sort_equilibria(eqs)
    truncated = len(eqs) > ds_cfg["max_equilibria"]
    eqs = eqs[: ds_cfg["max_equilibria"]]
    return LabeledGame(eqs, enumerated and not degenerate and not truncated, degenerate, prov)
