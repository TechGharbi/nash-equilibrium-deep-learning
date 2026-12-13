"""NASH AI LAB - interface Streamlit : `streamlit run scripts/app.py` (streamlit + torch + plotly).
Toute la logique scientifique est dans nashlab.app.service (inchangée) ; ce fichier ne fait que la présentation."""
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
import streamlit as st                                # noqa: E402

from nashlab.app import charts, service, theme        # noqa: E402
from nashlab.core.payoffs import expected_payoffs     # noqa: E402
from nashlab.games.generator import DISTRIBUTIONS     # noqa: E402
from nashlab.models import count_parameters           # noqa: E402

st.set_page_config(page_title="NASH AI LAB", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
theme.inject_css()


def frac(v):
    f = Fraction(float(v)).limit_denominator(1000)
    return "0" if abs(v) < 1e-12 else (f"{f.numerator}/{f.denominator}" if abs(float(f) - v) < 1e-6 else f"{v:.4f}")


def vec(v):
    return "(" + ", ".join(frac(a) for a in v) + ")"


def fmt_gap(v):
    return "—" if v != v else ("< 1e-15" if v < 1e-15 else f"{v:.2e}")


def fmt_table(t):
    d = t.copy()
    d["écart_Nash"] = d["écart_Nash"].map(fmt_gap)
    d["dist_au_solveur"] = d["dist_au_solveur"].map(lambda v: "—" if v != v else f"{v:.4f}")
    d["temps_ms"] = d["temps_ms"].map(lambda v: "—" if v != v else f"{v:.3f}")
    d["contraintes_ok"] = d["contraintes_ok"].map(lambda v: "✓" if v else "✗")
    return d


@st.cache_resource
def get_model(path):
    return service.load_checkpoint(path)


presets, ckpts = service.preset_games(), service.find_checkpoints(ROOT / "runs")
DEFAULT_A, DEFAULT_B = "2 0\n0 1", "1 0\n0 2"

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f'<div style="display:flex;gap:.6rem;align-items:center">{theme.LOGO}<b style="letter-spacing:.14em">NASH AI LAB</b></div>', unsafe_allow_html=True)
    st.markdown('<div class="side-title">01 · Game Configuration</div>', unsafe_allow_html=True)
    source = st.radio("Source du jeu", ["Jeu prédéfini", "Jeu aléatoire", "Saisie manuelle"], key="source")
    if source == "Jeu prédéfini":
        game_name = st.selectbox("Jeu", list(presets), key="preset")
    elif source == "Jeu aléatoire":
        m_in = st.number_input("Stratégies de J1 (m)", 1, service.MAX_SIZE, 5, key="rand_m")
        n_in = st.number_input("Stratégies de J2 (n)", 1, service.MAX_SIZE, 5, key="rand_n")
        dist_in = st.selectbox("Distribution des gains", sorted(DISTRIBUTIONS), key="rand_dist")
        seed_in = st.number_input("Graine", 0, 10**6, 0, key="rand_seed")
    else:
        a_text = st.text_area("Matrice A (gains de J1)", DEFAULT_A, key="A_text", height=110,
                              help="Une ligne par stratégie de J1 ; colonnes séparées par espace ou virgule ; fractions admises (1/2).")
        b_text = st.text_area("Matrice B (gains de J2)", DEFAULT_B, key="B_text", height=110)
    st.markdown('<div class="side-title">02 · AI Configuration</div>', unsafe_allow_html=True)
    use_nn = st.checkbox("Prédiction neuronale", value=bool(ckpts), disabled=not ckpts, key="use_nn")
    ckpt_label = st.selectbox("Modèle", list(ckpts) or ["(aucun checkpoint dans runs/)"], key="model", disabled=not ckpts)
    do_polish = st.checkbox("Polissage (équilibre exact vérifié)", value=True, key="polish")
    st.markdown('<div class="side-title">03 · Action</div>', unsafe_allow_html=True)
    go = st.button("Lancer l'analyse", type="primary", key="go", use_container_width=True)

try:
    if source == "Jeu prédéfini":
        A, B = presets[game_name]
    elif source == "Jeu aléatoire":
        A, B = service.random_game(m_in, n_in, dist_in, seed_in)
    else:
        A, B = service.validate_game(service.parse_matrix(a_text), service.parse_matrix(b_text))
except ValueError as e:
    theme.hero()
    st.error(f"Jeu invalide : {e}")
    st.stop()

m, n = A.shape
with st.sidebar:                                      # paramètres du jeu (affichage)
    chips = [f"{m}×{n}", f"max A = {A.max():g}", f"min A = {A.min():g}"]
    if source == "Jeu aléatoire":
        chips += [dist_in, f"graine {seed_in}"]
    st.markdown("".join(f'<span class="side-chip">{c}</span>' for c in chips), unsafe_allow_html=True)

# ----------------------------------------------------------------- hero + matrices
theme.hero()
theme.section("Game Matrix Visualization")
st.plotly_chart(charts.heatmaps(A, B), use_container_width=True, config={"displaylogo": False})

if go:
    model = get_model(str(ckpts[ckpt_label])) if (use_nn and ckpts) else None
    with st.status("Analyse en cours…", expanded=False) as status:
        status.update(label="Solveur exact…")
        st.session_state["cmp"] = service.compare(A, B, model, do_polish, label="Réseau")
        st.session_state["nn_info"] = dict(label=ckpt_label, cls=type(model).__name__, params=count_parameters(model)) if model is not None else None
        status.update(label="Analyse terminée", state="complete")
    st.toast("Analyse terminée", icon="✅")
cmp = st.session_state.get("cmp")
if cmp is None or not (np.array_equal(cmp.A, A) and np.array_equal(cmp.B, B)):
    st.markdown('<div class="glass" style="text-align:center;margin-top:1rem">Configurez le jeu dans le panneau de gauche puis cliquez sur <b>Lancer l\'analyse</b>.</div>', unsafe_allow_html=True)
    st.stop()

# ----------------------------------------------------------------- tableau de bord des résultats
table = cmp.table()
theme.section("Results Dashboard")
nn_row = table[table["méthode"].str.startswith("Réseau") & table["méthode"].str.contains("brut")]
dist = float(nn_row["dist_au_solveur"].iloc[0]) if len(nn_row) else float("nan")
if cmp.polished is not None:
    val_txt, val_tone = (cmp.polished.status, "ok") if cmp.polished.equilibria else ("échec du polissage", "err")
elif cmp.nn is not None:
    val_txt, val_tone = cmp.nn.status, "violet"
else:
    val_txt, val_tone = cmp.solver.status, "ok"
cards = [theme.stat_card("target", "Équilibres exacts", len(cmp.solver.equilibria), cmp.solver.note, "cyan"),
         theme.stat_card("cpu", "Nash Gap (réseau)", fmt_gap(cmp.nn.gap(cmp.A, cmp.B)) if cmp.nn else "—", "0 = équilibre exact", "violet"),
         theme.stat_card("shield", "Validation", val_txt, "statut du résultat réseau" if cmp.nn else "statut du solveur", val_tone),
         theme.stat_card("timer", "Temps (solveur)", f"{cmp.solver.time_ms:.2f} ms", f"réseau : {cmp.nn.time_ms:.2f} ms" if cmp.nn else "meilleur de 2 exécutions", "cyan"),
         theme.stat_card("ruler", "Distance au solveur", f"{dist:.4f}" if dist == dist else "—", "variation totale, au plus proche équilibre", "violet")]
for col, c in zip(st.columns(5), cards):
    col.markdown(c, unsafe_allow_html=True)

tab_cmp, tab_exact, tab_nn, tab_def = st.tabs(["Comparison", "Exact Solver", "Neural Network", "Definitions & Limitations"])

with tab_cmp:
    theme.section("Exact Solver vs Neural Network vs Neural Network + Polishing")
    st.dataframe(fmt_table(table), use_container_width=True, hide_index=True)
    st.plotly_chart(charts.profiles(cmp.profiles(), m, n), use_container_width=True, config={"displaylogo": False})
    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.gaps(table), use_container_width=True, config={"displaylogo": False})
    c2.plotly_chart(charts.times(table), use_container_width=True, config={"displaylogo": False})
    theme.note("Temps = meilleur de 2 exécutions, CPU, hors initialisation. Le réseau brut n'est PAS un équilibre exact tant qu'il n'est pas vérifié.")

with tab_exact:
    theme.section("Exact Solver")
    st.markdown(f"**{cmp.solver.name}** — {cmp.solver.note} — {cmp.solver.time_ms:.2f} ms")
    rows = []
    for k, (x, y) in enumerate(cmp.solver.equilibria, 1):
        u1, u2 = expected_payoffs(cmp.A, cmp.B, x, y)
        rows.append({"#": k, "σ1 (J1)": vec(x), "σ2 (J2)": vec(y), "u1": frac(u1), "u2": frac(u2),
                     "supports": f"{{{', '.join(f'A{i+1}' for i in np.flatnonzero(x > 1e-9))}}} / {{{', '.join(f'B{j+1}' for j in np.flatnonzero(y > 1e-9))}}}"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab_nn:
    theme.section("Neural Network")
    theme.flow([("Payoff Matrices", f"A, B  ({m}×{n}), normalisées dans [0, 1]"), ("Neural Network", "passe avant + softmax"),
                ("Predicted Strategies", "x (J1) et y (J2)"), ("Nash Validation", "écart de Nash mesuré · polissage")])
    info = st.session_state.get("nn_info")
    if cmp.nn is None or info is None:
        st.info("Réseau non utilisé (case décochée ou aucun checkpoint).")
    else:
        st.markdown(f'<div class="glass"><b>Modèle sélectionné</b> : {info["label"]}<br>Classe : <code>{info["cls"]}</code> · {info["params"]:,} paramètres entraînables<br>'
                    f'Entrées : A et B (2 canaux, {m}×{n}) · Sorties : x ∈ Δ{m}, y ∈ Δ{n} (softmax)</div>'.replace(",", " "), unsafe_allow_html=True)
        x, y = cmp.nn.equilibria[0]
        st.markdown(f"**Prédiction brute** ({cmp.nn.status}) — {cmp.nn.time_ms:.2f} ms")
        st.code(f"σ1 = {vec(x)}\nσ2 = {vec(y)}\nécart de Nash normalisé = {cmp.nn.gap(cmp.A, cmp.B):.3e}")
        if cmp.polished is not None:
            if cmp.polished.equilibria:
                px, py = cmp.polished.equilibria[0]
                st.success(f"Polissage réussi : équilibre exact vérifié ({cmp.polished.time_ms:.2f} ms au total)")
                st.code(f"σ1 = {vec(px)}\nσ2 = {vec(py)}")
            else:
                st.warning("Polissage impossible : aucun équilibre exact n'a été trouvé près de la prédiction. La prédiction brute reste une approximation.")

with tab_def:
    theme.section("Definitions & Limitations")
    st.markdown("""
**Équilibre de Nash** : chaque joueur joue une meilleure réponse à l'autre. **Écart de Nash** (normalisé par l'étendue des gains) :
`max( max_i (Ay)_i − xᵀAy , max_j (Bᵀx)_j − xᵀBy )` ; il vaut 0 si et seulement si (x, y) est un équilibre.

**Statuts** — *exact* : solveur + vérification ; *poli-exact* : prédiction du réseau tirée vers un équilibre exact puis vérifiée ;
*approximatif* : prédiction brute, qualifiée uniquement par son écart de Nash mesuré.

**Un jeu peut avoir plusieurs équilibres** : la comparaison se fait par l'écart de Nash (valable pour tout équilibre), pas par la distance
à une « bonne » solution unique. La colonne *dist_au_solveur* n'a de sens complet que si la liste du solveur est complète.

**Limites mesurées** (3 graines, résultats du projet) : écart moyen du réseau ≈ 0,005 sur les tailles vues (2 à 6), ≈ 0,03 (`gap_sup`) ou
≈ 0,013 (`gap`) pour 15 à 40 stratégies ; polissage réussi dans ≈ 95 % des cas (tailles vues) contre ≈ 70 % (15 à 40). Lemke-Howson reste
plus rapide que le réseau jusqu'à environ 10×10 sur CPU ; le réseau n'a un avantage de temps (≤ 3×) qu'à partir de 15×15.
""")