"""Graphiques Plotly interactifs (thème sombre). Reçoivent les données réelles calculées par service.compare()."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

TXT, MUTED, GRID = "#F8FAFC", "#94A3B8", "rgba(148,163,184,.15)"
SERIES = ["#22D3EE", "#A855F7", "#3B82F6", "#D946EF", "#22C55E", "#F59E0B"]
SCALE = [[0, "#0B1226"], [0.45, "#3B82F6"], [0.75, "#22D3EE"], [1, "#A855F7"]]


def _style(fig, h, bottom=40):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=TXT, size=13),
                      margin=dict(l=10, r=10, t=60, b=bottom), legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.28, x=0.5, xanchor="center"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True); fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_annotations(font=dict(size=14, color=TXT))
    return fig


def short_name(method, k=None, many=False):
    base = "Réseau + polissage" if "polissage" in method else ("Réseau" if method.startswith("Réseau") else "Solveur exact")
    return f"{base} #{k}" if many and k not in (None, "-") else base


def heatmaps(A, B):
    m, n = A.shape
    fig = make_subplots(rows=1, cols=2, subplot_titles=(f"Payoff Matrix A — Player 1 ({m}×{n})", f"Payoff Matrix B — Player 2 ({m}×{n})"), horizontal_spacing=0.12)
    show = A.size <= 100
    for k, M in enumerate((A, B), 1):
        fig.add_trace(go.Heatmap(z=M, x=[f"B{j + 1}" for j in range(n)], y=[f"A{i + 1}" for i in range(m)], colorscale=SCALE, xgap=2, ygap=2,
                                 text=[[f"{v:g}" for v in row] for row in M] if show else None, texttemplate="%{text}" if show else None,
                                 colorbar=dict(len=0.85, thickness=10, x=0.44 if k == 1 else 1.0, tickfont=dict(color=MUTED)),
                                 hovertemplate="%{y} × %{x}: %{z:g}<extra></extra>"), row=1, col=k)
    fig.update_yaxes(autorange="reversed")                      # étiquettes en bas : plus de collision avec les titres
    return _style(fig, 330 if max(m, n) <= 12 else 460, 30)


def profiles(profiles, m, n):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Stratégie mixte de J1", "Stratégie mixte de J2"), horizontal_spacing=0.1)
    label = m <= 12 and n <= 12
    for k, (name, (x, y)) in enumerate(profiles.items()):
        c = SERIES[k % len(SERIES)]
        for col, vals, pre in ((1, x, "A"), (2, y, "B")):
            fig.add_trace(go.Bar(x=[f"{pre}{i + 1}" for i in range(len(vals))], y=vals, name=name, marker_color=c, legendgroup=name, showlegend=(col == 1),
                                 text=[f"{v:.2f}" if v > 0.005 else "" for v in vals] if label else None, textposition="outside",
                                 hovertemplate="%{x}: %{y:.4f}<extra>" + name + "</extra>"), row=1, col=col)
    fig.update_layout(barmode="group", bargap=0.25); fig.update_yaxes(range=[0, 1.12], title_text="probabilité")
    return _style(fig, 400, 70)


def gaps(table):
    t = table.dropna(subset=["écart_Nash"])
    many = (t.groupby("méthode").size() > 1).any()
    lab = [short_name(r.méthode, r.équilibre, many) for r in t.itertuples()]
    fig = go.Figure(go.Bar(x=lab, y=np.maximum(t["écart_Nash"].values, 1e-17), marker_color=SERIES[:len(t)] if len(t) <= 6 else SERIES[0],
                           hovertemplate="%{x}<br>écart de Nash = %{y:.3e}<extra></extra>"))
    fig.add_hline(y=1e-9, line_dash="dash", line_color="#22C55E", annotation_text="seuil exact 1e-9", annotation_font_color="#22C55E", annotation_position="top left")
    fig.update_yaxes(type="log", range=[-17.5, 0], tickformat=".0e", dtick=4, title_text="écart de Nash normalisé")
    fig.update_xaxes(tickangle=0); fig.update_layout(title=dict(text="Qualité des solutions (plus bas = meilleur)", font=dict(size=15)))
    return _style(fig, 360, 40)


def times(table):
    t = table.dropna(subset=["temps_ms"])
    lab = [short_name(r.méthode) for r in t.itertuples()]
    fig = go.Figure(go.Bar(x=lab, y=t["temps_ms"], marker_color=SERIES[:len(t)], text=[f"{v:.2f} ms" for v in t["temps_ms"]], textposition="outside",
                           hovertemplate="%{x}<br>%{y:.3f} ms<extra></extra>"))
    fig.update_yaxes(title_text="ms (meilleur de 2 exécutions)", rangemode="tozero"); fig.update_xaxes(tickangle=0)
    fig.update_layout(title=dict(text="Temps d'exécution", font=dict(size=15)))
    return _style(fig, 360, 40)