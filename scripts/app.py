"""Interface Streamlit : lancer avec  `streamlit run scripts/app.py`  (nécessite streamlit + torch)."""
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
import streamlit as st                                # noqa: E402

from nashlab.app import plots, service                # noqa: E402
from nashlab.core.payoffs import expected_payoffs     # noqa: E402
from nashlab.games.generator import DISTRIBUTIONS     # noqa: E402

st.set_page_config(page_title="Équilibre de Nash en stratégies mixtes", layout="wide")


def frac(v):
    f = Fraction(float(v)).limit_denominator(1000)
    return "0" if abs(v) < 1e-12 else (f"{f.numerator}/{f.denominator}" if abs(float(f) - v) < 1e-6 else f"{v:.4f}")


def vec(v):
    return "(" + ", ".join(frac(a) for a in v) + ")"


@st.cache_resource
def get_model(path):
    return service.load_checkpoint(path)


presets, ckpts = service.preset_games(), service.find_checkpoints(ROOT / "runs")
DEFAULT_A, DEFAULT_B = "2 0\n0 1", "1 0\n0 2"

st.title("Équilibre de Nash en stratégies mixtes")
st.caption("Solveur exact (Partie I) · réseau de neurones (Partie II) · comparaison vérifiée mathématiquement")

with st.sidebar:
    st.header("1. Le jeu")
    source = st.radio("Source", ["Jeu prédéfini", "Jeu aléatoire", "Saisie manuelle"], key="source")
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
    st.header("2. Le réseau")
    use_nn = st.checkbox("Prédire avec le réseau", value=bool(ckpts), disabled=not ckpts, key="use_nn")
    ckpt_label = st.selectbox("Modèle", list(ckpts) or ["(aucun checkpoint dans runs/)"], key="model", disabled=not ckpts)
    do_polish = st.checkbox("Tenter le polissage (équilibre exact vérifié)", value=True, key="polish")
    go = st.button("Résoudre et comparer", type="primary", key="go")

try:
    if source == "Jeu prédéfini":
        A, B = presets[game_name]
    elif source == "Jeu aléatoire":
        A, B = service.random_game(m_in, n_in, dist_in, seed_in)
    else:
        A, B = service.validate_game(service.parse_matrix(a_text), service.parse_matrix(b_text))
except ValueError as e:
    st.error(f"Jeu invalide : {e}")
    st.stop()

m, n = A.shape
st.subheader(f"Jeu {m}×{n}")
st.pyplot(plots.heatmaps(A, B))

if go:
    model = get_model(str(ckpts[ckpt_label])) if (use_nn and ckpts) else None
    with st.spinner("Résolution..."):
        st.session_state["cmp"] = service.compare(A, B, model, do_polish, label="Réseau")
cmp = st.session_state.get("cmp")
if cmp is None or not (np.array_equal(cmp.A, A) and np.array_equal(cmp.B, B)):
    st.info("Cliquez sur « Résoudre et comparer » dans le panneau de gauche.")
    st.stop()

tab_cmp, tab_exact, tab_nn, tab_def = st.tabs(["Comparaison", "Solveur exact", "Réseau de neurones", "Définitions et limites"])

with tab_cmp:
    table = cmp.table()
    c1, c2, c3 = st.columns(3)
    c1.metric("Équilibres exacts trouvés", len(cmp.solver.equilibria))
    if cmp.nn is not None:
        c2.metric("Écart de Nash du réseau (brut)", f"{cmp.nn.gap(cmp.A, cmp.B):.2e}")
        c3.metric("Après polissage", cmp.polished.status if cmp.polished else "-")
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.pyplot(plots.profiles_figure(cmp.profiles(), m, n))
    st.pyplot(plots.gaps_figure(table))
    st.caption("Temps = meilleur de 2 exécutions, CPU, hors initialisation. Le réseau brut n'est PAS un équilibre exact tant qu'il n'est pas vérifié.")

with tab_exact:
    st.write(f"**{cmp.solver.name}** — {cmp.solver.note} — {cmp.solver.time_ms:.2f} ms")
    rows = []
    for k, (x, y) in enumerate(cmp.solver.equilibria, 1):
        u1, u2 = expected_payoffs(cmp.A, cmp.B, x, y)
        rows.append({"#": k, "σ1 (J1)": vec(x), "σ2 (J2)": vec(y), "u1": frac(u1), "u2": frac(u2),
                     "supports": f"{{{', '.join(f'A{i+1}' for i in np.flatnonzero(x > 1e-9))}}} / {{{', '.join(f'B{j+1}' for j in np.flatnonzero(y > 1e-9))}}}"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab_nn:
    if cmp.nn is None:
        st.info("Réseau non utilisé (case décochée ou aucun checkpoint).")
    else:
        x, y = cmp.nn.equilibria[0]
        st.write(f"**Prédiction brute** ({cmp.nn.status}) — {cmp.nn.time_ms:.2f} ms")
        st.code(f"σ1 = {vec(x)}\nσ2 = {vec(y)}\nécart de Nash normalisé = {cmp.nn.gap(cmp.A, cmp.B):.3e}")
        if cmp.polished is not None:
            if cmp.polished.equilibria:
                px, py = cmp.polished.equilibria[0]
                st.success(f"Polissage réussi : équilibre exact vérifié ({cmp.polished.time_ms:.2f} ms au total)")
                st.code(f"σ1 = {vec(px)}\nσ2 = {vec(py)}")
            else:
                st.warning("Polissage impossible : aucun équilibre exact n'a été trouvé près de la prédiction. "
                           "La prédiction brute reste une approximation.")

with tab_def:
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
