"""Modèle de référence BiCNN (thèse de D. Wu, chapitre 3, §3.3 p.36-38 et Table 3.1 p.44).

Entrée (B, 2, m, n) = canaux (A, B). CNN partagé (4 convolutions 3x3) puis un CNN spécifique par joueur
(4 convolutions 3x3), BatchNorm + LeakyReLU. Pooling global : canaux+largeur -> vecteur de taille m (joueur 1),
canaux+longueur -> vecteur de taille n (joueur 2) ; softmax -> stratégies mixtes.
Hypothèse d'implémentation : la thèse ne précise pas l'opérateur de pooling ; on utilise la moyenne.
"""
import torch
from torch import nn


def _block(c_in, c_out, slope):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.LeakyReLU(slope))


def _stack(c_in, channels, slope):
    layers = []
    for c in channels:
        layers.append(_block(c_in, c, slope)); c_in = c
    return nn.Sequential(*layers), c_in


class BiCNN(nn.Module):
    def __init__(self, shared_channels=(8, 16, 32, 64), branch_channels=(32, 16, 16, 8),
                 negative_slope=0.01, pooling="mean"):
        super().__init__()
        if pooling not in ("mean", "max"):
            raise ValueError("pooling doit valoir 'mean' ou 'max'")
        self.pooling = pooling
        self.shared, c = _stack(2, shared_channels, negative_slope)
        self.branch1, _ = _stack(c, branch_channels, negative_slope)
        self.branch2, _ = _stack(c, branch_channels, negative_slope)

    def _pool(self, f, dims):
        return f.mean(dim=dims) if self.pooling == "mean" else f.amax(dim=dims)

    def forward(self, A, B):
        """A, B : (batch, m, n) normalisés. Retourne les logits (batch, m) et (batch, n)."""
        h = self.shared(torch.stack([A, B], dim=1))
        return self._pool(self.branch1(h), (1, 3)), self._pool(self.branch2(h), (1, 2))

    def probabilities(self, A, B):
        lx, ly = self.forward(A, B)
        return torch.softmax(lx, dim=-1), torch.softmax(ly, dim=-1)
