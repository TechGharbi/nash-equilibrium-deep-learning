"""Couche de service de l'interface (aucune dépendance à Streamlit) : saisie, résolution, prédiction, comparaison.

Statuts de solution, jamais confondus :
  exact        : produite par un solveur et vérifiée (écart de Nash ~ 1e-15)
  poli-exact   : prédiction du réseau tirée vers un équilibre exact PUIS vérifiée
  approximatif : prédiction brute du réseau ; seule la valeur mesurée de l'écart de Nash la qualifie
"""
import re
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.equilibrium import check_profile, nash_gap
from ..data.labeling import is_degenerate, lh_label_subset
from ..evaluation.experiments import MODEL_FAMILIES, BASE_SEED
from ..evaluation.metrics import predict_game
from ..games.classics import classic_games
from ..games.generator import generate_game, DISTRIBUTIONS
from ..games.known import stag_hunt, cyclic_zero_sum
from ..solvers import support_enumeration, count_supports, lemke_howson
from ..solvers.polish import polish
from ..training.checkpoint import load_model

EXACT, POLISHED, APPROX, FAILED = "exact", "poli-exact", "approximatif", "échec"
MAX_SIZE = 60


# ---------------------------------------------------------------- saisie
def parse_matrix(text):
    """Texte -> matrice. Lignes séparées par retour à la ligne ou ';', colonnes par espace/virgule ; fractions admises."""
    rows = [r for r in re.split(r"[\n;]+", text.strip()) if r.strip()]
    if not rows:
        raise ValueError("matrice vide")
    try:
        mat = [[float(Fraction(t)) for t in re.split(r"[,\s]+", r.strip()) if t] for r in rows]
    except (ValueError, ZeroDivisionError):
        raise ValueError("valeur non numérique (nombres ou fractions comme 1/2 attendus)")
    if len({len(r) for r in mat}) != 1:
        raise ValueError("toutes les lignes doivent avoir le même nombre de colonnes")
    M = np.array(mat, dtype=float)
    if not np.isfinite(M).all():
        raise ValueError("valeurs non finies")
    return M


def parse_pairs_text(text):
    """Format du devoir maison : ligne « m n » puis m lignes de n paires « gainJ1,gainJ2 »."""
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]
    m, n = (int(t) for t in lines[0].split())
    if len(lines) != m + 1:
        raise ValueError(f"{m} lignes de gains attendues")
    A, B = np.zeros((m, n)), np.zeros((m, n))
    for i, line in enumerate(lines[1:]):
        toks = line.split()
        if len(toks) != n or not all("," in t for t in toks):
            raise ValueError(f"ligne {i + 1} : {n} paires « a,b » attendues")
        for j, t in enumerate(toks):
            a, b = t.split(",")
            A[i, j], B[i, j] = float(Fraction(a)), float(Fraction(b))
    return A, B


def validate_game(A, B):
    if A.shape != B.shape:
        raise ValueError(f"A {A.shape} et B {B.shape} doivent avoir la même forme")
    if A.ndim != 2 or min(A.shape) < 1:
        raise ValueError("matrices 2D non vides attendues")
    if max(A.shape) > MAX_SIZE:
        raise ValueError(f"taille limitée à {MAX_SIZE} stratégies par joueur dans l'interface")
    return A, B


def preset_games():
    """Jeux prédéfinis (équilibres connus ou vérifiables)."""
    g = {name: (A, B) for name, (A, B, _) in classic_games().items()}
    A, B, _ = stag_hunt(); g["stag_hunt"] = (A, B)
    for n in (3, 5):
        A, B, _ = cyclic_zero_sum(n); g[f"cyclic_zero_sum_{n}"] = (A, B)
    return g


def random_game(m, n, distribution="uniform", seed=0):
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"distribution inconnue : {distribution}")
    return validate_game(*generate_game(int(m), int(n), distribution, seed=int(seed)))


def _timed(fn, repeat_below_ms=2000.0):
    """Exécute fn ; si elle est rapide, la relance une fois et retient le MEILLEUR temps (exclut le coût
    d'initialisation du premier appel : imports, allocation). Retourne (résultat, temps_ms)."""
    t = time.perf_counter(); out = fn(); ms = 1e3 * (time.perf_counter() - t)
    if ms < repeat_below_ms:
        t = time.perf_counter(); fn(); ms = min(ms, 1e3 * (time.perf_counter() - t))
    return out, ms


# ---------------------------------------------------------------- résultats
@dataclass
class MethodResult:
    name: str
    status: str
    equilibria: list = field(default_factory=list)       # liste de (x, y)
    time_ms: float = 0.0
    note: str = ""

    def gap(self, A, B):
        return max((nash_gap(A, B, x, y, normalized=True) for x, y in self.equilibria), default=float("nan"))


def solve_exact(A, B, max_supports=5000):
    """Solveur exact : énumération des supports (liste complète) si le jeu est petit, sinon Lemke-Howson."""
    m, n = A.shape

    def run_lh(labels):
        out = []
        for k in labels:
            try:
                out.append(lemke_howson(A, B, k))
            except RuntimeError:
                continue
        return out

    if count_supports(m, n, "equal") <= max_supports:
        eqs, ms = _timed(lambda: support_enumeration(A, B, method="direct").equilibria)
        name, complete = "Énumération des supports", True
    else:
        eqs, ms = _timed(lambda: run_lh(lh_label_subset(m, n, 6)))
        name, complete = "Lemke-Howson", False
    if not eqs:                                              # jeu dégénéré : filet de sécurité
        eqs, ms = _timed(lambda: run_lh([0]))
        name, complete = "Lemke-Howson", False
    if is_degenerate(A, B, eqs):
        complete = False
    seen, uniq = [], []
    for e in eqs:
        if not any(np.allclose(e.x, u.x, atol=1e-7) and np.allclose(e.y, u.y, atol=1e-7) for u in uniq):
            uniq.append(e)
    note = "liste complète des équilibres" if complete else "liste PARTIELLE (un jeu peut en avoir davantage)"
    return MethodResult(name, EXACT, [(e.x, e.y) for e in uniq], ms, note)


def predict_nn(A, B, model, label="Réseau"):
    (x, y), ms = _timed(lambda: predict_game(model, A, B))
    return MethodResult(label + " (brut)", APPROX, [(x, y)], ms,
                        "prédiction : seule la valeur de l'écart de Nash la qualifie")


def polish_nn(A, B, raw):
    res, ms = _timed(lambda: polish(A, B, *raw.equilibria[0]))
    if res is None:
        return MethodResult("Réseau + polissage", FAILED, [], ms, "aucun équilibre exact trouvé près de la prédiction")
    return MethodResult("Réseau + polissage", POLISHED, [res], ms + raw.time_ms, "équilibre exact vérifié")


def tv_to_nearest(x, y, eqs):
    """Distance de variation totale (max des deux joueurs) au plus proche équilibre de la liste."""
    return min((max(0.5 * np.abs(x - ex).sum(), 0.5 * np.abs(y - ey).sum()) for ex, ey in eqs), default=float("nan"))


@dataclass
class Comparison:
    A: np.ndarray
    B: np.ndarray
    solver: MethodResult
    nn: MethodResult = None
    polished: MethodResult = None

    def results(self):
        return [r for r in (self.solver, self.nn, self.polished) if r is not None]

    def table(self):
        """Une ligne par (méthode, équilibre) : statut, écart de Nash, contraintes, distance au solveur, temps."""
        rows = []
        for r in self.results():
            for k, (x, y) in enumerate(r.equilibria or [(None, None)]):
                if x is None:
                    rows.append(dict(méthode=r.name, statut=r.status, équilibre="-", écart_Nash=np.nan,
                                     contraintes_ok=False, dist_au_solveur=np.nan, temps_ms=r.time_ms, remarque=r.note))
                    continue
                rep = check_profile(self.A, self.B, x, y, tol=1e-7)
                rows.append(dict(méthode=r.name, statut=r.status, équilibre=k + 1, écart_Nash=rep.gap_normalized,
                                 contraintes_ok=bool(rep.simplex_error <= 1e-7 and rep.min_prob >= -1e-7),
                                 dist_au_solveur=np.nan if r is self.solver else tv_to_nearest(x, y, self.solver.equilibria),
                                 temps_ms=r.time_ms if k == 0 else np.nan, remarque=r.note if k == 0 else ""))
        return pd.DataFrame(rows)

    def profiles(self):
        """Dict nom -> (x, y) pour les figures (1er équilibre par méthode ; tous les exacts du solveur)."""
        out = {}
        for r in self.results():
            for k, (x, y) in enumerate(r.equilibria):
                out[r.name if len(r.equilibria) == 1 else f"{r.name} #{k + 1}"] = (x, y)
        return out


def compare(A, B, model=None, do_polish=True, max_supports=5000, label="Réseau"):
    A, B = validate_game(np.asarray(A, float), np.asarray(B, float))
    cmp = Comparison(A, B, solve_exact(A, B, max_supports))
    if model is not None:
        cmp.nn = predict_nn(A, B, model, label)
        if do_polish:
            cmp.polished = polish_nn(A, B, cmp.nn)
    return cmp


# ---------------------------------------------------------------- modèles
def find_checkpoints(runs_root):
    """{libellé: chemin best.pt} : modèles principaux (graine 2026) puis tous les autres trouvés."""
    root, out = Path(runs_root), {}
    for label, (base, _) in MODEL_FAMILIES.items():
        p = root / base / "best.pt"
        if p.exists():
            out[f"{label} (graine {BASE_SEED})"] = p
    for p in sorted(root.glob("seeds/*/best.pt")):
        out[f"{p.parent.name}"] = p
    return out


def load_checkpoint(path):
    model, _ = load_model(path)
    return model
