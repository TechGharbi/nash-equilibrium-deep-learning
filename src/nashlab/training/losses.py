"""Fonctions de perte (Module 4). Gains normalisés dans [0, 1] : tous les écarts sont dans [0, 1].

  gap       : regret de Nash lissé  sum_i  tau*logsumexp(u_i/tau) - u_i(x, y)  (>= écart exact, sans étiquette)
  gap_sup   : gap + lambda * KL au plus proche équilibre connu (jeux à liste COMPLÈTE seulement)
  value     : perte de la thèse (Eq. 3.8, p.37) : erreur sur les VALEURS d'un équilibre de référence (baseline)

Un jeu peut avoir plusieurs équilibres : la perte supervisée prend le MIN sur l'ensemble des équilibres connus
(on ne pénalise pas le choix d'un autre équilibre valide), et la perte `gap` n'utilise aucune étiquette.
"""
import torch

LOSS_MODES = ("gap", "gap_sup", "value")


def pure_payoffs(A, B, x, y):
    """Gains de chaque stratégie pure : u1 = A y (batch, m), u2 = B^T x (batch, n)."""
    return torch.einsum("bmn,bn->bm", A, y), torch.einsum("bmn,bm->bn", B, x)


def nash_gaps(A, B, x, y, tau=None):
    """Regrets (g1, g2) par jeu. tau=None : max exact ; sinon max lissé tau*logsumexp(u/tau) >= max."""
    u1, u2 = pure_payoffs(A, B, x, y)
    if tau is None:
        m1, m2 = u1.amax(-1), u2.amax(-1)
    else:
        m1, m2 = tau * torch.logsumexp(u1 / tau, -1), tau * torch.logsumexp(u2 / tau, -1)
    return m1 - (x * u1).sum(-1), m2 - (y * u2).sum(-1)


def exact_gap(A, B, x, y):
    """Écart de Nash exact par jeu = max(g1, g2) (gains déjà normalisés)."""
    g1, g2 = nash_gaps(A, B, x, y, tau=None)
    return torch.maximum(g1, g2)


def nearest_equilibrium_kl(x, y, eq_x, eq_y, eq_mask, eps=1e-8):
    """min_k [ KL(x*_k || x) + KL(y*_k || y) ] par jeu ; eq_* : (batch, K, .), eq_mask : (batch, K)."""
    kl_x = (eq_x * (torch.log(eq_x + eps) - torch.log(x + eps)[:, None, :])).sum(-1)
    kl_y = (eq_y * (torch.log(eq_y + eps) - torch.log(y + eps)[:, None, :])).sum(-1)
    kl = (kl_x + kl_y).masked_fill(~eq_mask, float("inf"))
    return kl.min(dim=1).values


def value_loss(A, B, x, y, eq_x, eq_y):
    """Perte de la thèse (3.8)-(3.9) avec ℓ = erreur quadratique ; référence = 1er équilibre stocké."""
    v1, v2 = (x * pure_payoffs(A, B, x, y)[0]).sum(-1), (y * pure_payoffs(A, B, x, y)[1]).sum(-1)
    ref_x, ref_y = eq_x[:, 0], eq_y[:, 0]
    r1, r2 = (ref_x * pure_payoffs(A, B, ref_x, ref_y)[0]).sum(-1), (ref_y * pure_payoffs(A, B, ref_x, ref_y)[1]).sum(-1)
    return 0.5 * ((v1 - r1) ** 2).mean() + 0.5 * ((v2 - r2) ** 2).mean()


def compute_loss(mode, batch, x, y, tau, lambda_sup=0.1):
    """Retourne (perte, dict de composantes en float). `batch` : tenseurs A, B, eq_x, eq_y, eq_mask, complete."""
    A, B = batch["A"], batch["B"]
    comps = {}
    with torch.no_grad():
        comps["gap_exact"] = float(exact_gap(A, B, x, y).mean())
    if mode == "value":
        loss = value_loss(A, B, x, y, batch["eq_x"], batch["eq_y"])
        comps["value"] = float(loss.detach())
        return loss, comps
    if mode not in ("gap", "gap_sup"):
        raise ValueError(f"perte inconnue : {mode} (choix : {LOSS_MODES})")
    g1, g2 = nash_gaps(A, B, x, y, tau)
    loss = (g1 + g2).mean()
    comps["gap_smooth"] = float(loss.detach())
    if mode == "gap_sup":
        w = batch["complete"].float()
        kl = nearest_equilibrium_kl(x, y, batch["eq_x"], batch["eq_y"], batch["eq_mask"])
        kl = torch.where(w > 0, kl, torch.zeros_like(kl))                  # évite inf*0 sur jeux incomplets
        sup = (kl * w).sum() / w.sum().clamp_min(1.0)
        comps["sup_kl"] = float(sup.detach())
        loss = loss + lambda_sup * sup
    return loss, comps
