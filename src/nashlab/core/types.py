"""Types de données partagés."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Equilibrium:
    """Un profil (x, y) candidat ou vérifié, avec son écart de Nash normalisé."""
    x: np.ndarray
    y: np.ndarray
    gap: float = float("nan")          # écart de Nash normalisé (voir core.equilibrium)
    degenerate: bool = False           # |supp(x)| != |supp(y)|

    @property
    def support_x(self):
        return tuple(int(i) for i in np.flatnonzero(self.x > 1e-9))

    @property
    def support_y(self):
        return tuple(int(j) for j in np.flatnonzero(self.y > 1e-9))


@dataclass
class SolverResult:
    """Résultat d'un solveur : équilibres trouvés + statistiques d'exécution."""
    equilibria: list
    stats: dict = field(default_factory=dict)
