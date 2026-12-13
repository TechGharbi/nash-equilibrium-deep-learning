"""Modèle proposé (adaptation, pas dans la thèse) : réseau équivariant aux permutations des stratégies.

Relabéliser les stratégies d'un joueur (permuter les lignes ou les colonnes de A et B) ne change pas le jeu :
la sortie doit suivre la permutation. Une convolution 3x3 suppose un voisinage significatif entre stratégies,
ce qui n'a pas de sens ici. Chaque couche combine donc, pour chaque case (i, j), sa valeur et des agrégats
symétriques : moyenne et MAX de sa ligne, moyenne et MAX de sa colonne, moyenne globale (le max est naturel :
les meilleures réponses sont des max). Aucun paramètre ne dépend de (m, n) : même réseau pour toute taille.
"""
import torch
from torch import nn


class EquiLayer(nn.Module):
    def __init__(self, c_in, c_out, slope=0.01):
        super().__init__()
        self.lin = nn.Conv2d(6 * c_in, c_out, 1)
        self.norm = nn.GroupNorm(1, c_out)          # statistiques symétriques : préserve l'équivariance
        self.act = nn.LeakyReLU(slope)

    def forward(self, H):
        row_mean, row_max = H.mean(3, keepdim=True), H.amax(3, keepdim=True)     # agrégats par ligne
        col_mean, col_max = H.mean(2, keepdim=True), H.amax(2, keepdim=True)     # agrégats par colonne
        glob = H.mean((2, 3), keepdim=True)
        z = torch.cat([H, row_mean.expand_as(H), row_max.expand_as(H),
                       col_mean.expand_as(H), col_max.expand_as(H), glob.expand_as(H)], dim=1)
        return self.act(self.norm(self.lin(z)))


class EquiNet(nn.Module):
    """Tronc commun + une branche par joueur ; la tête agrège (moyenne, max) sur l'autre axe."""

    def __init__(self, width=64, trunk_layers=3, branch_layers=2):
        super().__init__()
        layers, c = [], 2
        for _ in range(trunk_layers):
            layers.append(EquiLayer(c, width)); c = width
        self.trunk = nn.Sequential(*layers)
        self.branch1 = nn.Sequential(*[EquiLayer(width, width) for _ in range(branch_layers)])
        self.branch2 = nn.Sequential(*[EquiLayer(width, width) for _ in range(branch_layers)])
        self.head1 = nn.Conv1d(2 * width, 1, 1)
        self.head2 = nn.Conv1d(2 * width, 1, 1)

    def forward(self, A, B):
        """A, B : (batch, m, n) normalisés. Logits (batch, m) pour J1 et (batch, n) pour J2."""
        h = self.trunk(torch.stack([A, B], dim=1))
        f1, f2 = self.branch1(h), self.branch2(h)
        rows = torch.cat([f1.mean(3), f1.amax(3)], dim=1)       # (batch, 2c, m)
        cols = torch.cat([f2.mean(2), f2.amax(2)], dim=1)       # (batch, 2c, n)
        return self.head1(rows).squeeze(1), self.head2(cols).squeeze(1)

    def probabilities(self, A, B):
        lx, ly = self.forward(A, B)
        return torch.softmax(lx, dim=-1), torch.softmax(ly, dim=-1)
