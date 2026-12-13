"""Figures de l'interface (objets matplotlib Figure : pas d'état global, utilisables dans Streamlit et en notebook)."""
import numpy as np
from matplotlib.figure import Figure


def heatmaps(A, B):
    """Matrices de gains A (J1) et B (J2) ; valeurs annotées si le jeu est petit."""
    fig = Figure(figsize=(9, 3.6))
    for ax, M, title in zip(fig.subplots(1, 2), (A, B), ("Gains de J1 (A)", "Gains de J2 (B)")):
        im = ax.imshow(M, cmap="viridis", aspect="auto")
        ax.set_title(title); ax.set_xlabel("stratégie de J2 (colonne)"); ax.set_ylabel("stratégie de J1 (ligne)")
        if M.size <= 100:
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    ax.text(j, i, f"{M[i, j]:g}", ha="center", va="center", color="white", fontsize=8)
        ax.set_xticks(range(M.shape[1])); ax.set_yticks(range(M.shape[0]))
        ax.set_xticklabels([f"B{j + 1}" for j in range(M.shape[1])], fontsize=7)
        ax.set_yticklabels([f"A{i + 1}" for i in range(M.shape[0])], fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def profiles_figure(profiles, m, n):
    """Barres groupées : probabilités de chaque stratégie, une série par méthode/équilibre."""
    fig = Figure(figsize=(10, 3.8))
    axes = fig.subplots(1, 2)
    names = list(profiles)
    w = 0.8 / max(len(names), 1)
    for ax, size, who, idx in ((axes[0], m, "J1", 0), (axes[1], n, "J2", 1)):
        for k, name in enumerate(names):
            ax.bar(np.arange(size) + k * w, profiles[name][idx], w, label=name)
        ax.set_xticks(np.arange(size) + 0.4 - w / 2)
        ax.set_xticklabels([f"{'A' if idx == 0 else 'B'}{i + 1}" for i in range(size)], fontsize=7)
        ax.set_ylim(0, 1.02); ax.set_ylabel("probabilité"); ax.set_title(f"Stratégie mixte de {who}")
    axes[0].legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    return fig


def gaps_figure(table):
    """Écart de Nash (échelle log) par méthode : 0 = équilibre exact."""
    t = table.dropna(subset=["écart_Nash"]).copy()
    labels = [f"{r.méthode.split(' (')[0]}\n#{r.équilibre}" for r in t.itertuples()]
    fig = Figure(figsize=(8, 3.4))
    ax = fig.subplots()
    ax.bar(range(len(t)), np.maximum(t["écart_Nash"].values, 1e-17), color="#4c72b0")
    ax.set_yscale("log"); ax.set_xticks(range(len(t))); ax.set_xticklabels(labels, fontsize=6, rotation=45, ha="right")
    ax.axhline(1e-9, color="r", ls="--", lw=0.8); ax.text(0, 1.5e-9, "seuil 1e-9 (exact)", color="r", fontsize=7)
    ax.set_ylabel("écart de Nash normalisé"); ax.set_title("Qualité des solutions (plus bas = meilleur)")
    fig.tight_layout()
    return fig
