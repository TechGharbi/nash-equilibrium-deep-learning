# Plan de présentation (≈ 15 minutes + démonstration + questions)

Durée supposée : 15 min d'exposé + 3 min de démo. Si le temps imparti est différent, supprimer d'abord les diapositives 6 et 11.
Figures prêtes à l'emploi : `results/phase2/scaling.png`, `results/phase3/n_equilibria_distribution.png`, `results/phase4/learning_curves.png`,
`results/phase5/fig_exp4_generalization.png`, `fig_exp5_robustness.png`, `fig_exp6_timing.png`, `fig_gap_ecdf.png`, `docs/figures/app_*.png`.

| # | Diapositive | Contenu clé | Figure / source | min |
|---|---|---|---|---|
| 1 | Titre et plan | sujet, équipe, deux parties | | 0,5 |
| 2 | Problème | jeu bimatrice (A,B), stratégies mixtes, équilibre de Nash ; exemple « bataille des sexes » (3 équilibres) | | 1 |
| 3 | **Un jeu a plusieurs équilibres** | théorème de Wilson (nombre impair) ; conséquences : pas de « bonne » réponse unique → perte, données, évaluation | `n_equilibria_distribution.png` | 1 |
| 4 | Partie I — formulation | indifférence au support + **conditions hors support** (absentes de (3.5) p.35 de la thèse) ; système carré si |I|=|J| | | 1,5 |
| 5 | Partie I — méthodes | P1 énumération + BVLS ; P2 Fischer-Burmeister (système carré, Levenberg-Marquardt) ; Lemke-Howson (référence) | | 1,5 |
| 6 | Partie I — validation | classiques exacts, 328 jeux : nombre impair 100 %, 0 faux équilibre ; P2 non fiable à 100 % (75–100 %) ; coût `C(m+n,m)` | `scaling.png` | 1 |
| 7 | Données | 20 841 jeux ; tailles/distributions tenues à l'écart ; listes complètes vs partielles ; contrôle qualité (équilibres re-vérifiés) | tableau des paliers | 1 |
| 8 | Partie II — modèles | BiCNN (thèse, Table 3.1 p.44) vs **EquiNet** (équivariant aux permutations, moyenne + max) ; sortie softmax | schéma | 1,5 |
| 9 | **Fonction de perte** | écart de Nash lissé (sans étiquette) + KL au plus proche équilibre ; **contre-exemple** : la perte sur les valeurs (thèse, Eq. 3.8) peut être nulle pour un non-équilibre (Matching Pennies) | | 1,5 |
| 10 | Résultats : généralisation | écart 0,005 (tailles vues) → 0,011 (7–10) ; `gap_sup` se dégrade à 15–40 (0,032) alors que `gap` tient (0,013) ; BiCNN pire que l'uniforme à 15–40 | `fig_exp4_generalization.png` | 1,5 |
| 11 | Résultats : robustesse | zero_sum et covariant négatif = cas difficiles | `fig_exp5_robustness.png` | 0,5 |
| 12 | Du « presque » à l'exact : le polissage | support deviné → système exact → vérification ; 95 % → 69 % selon la taille ; statuts exact / poli-exact / approximatif | | 1 |
| 13 | Comparaison solveur vs réseau | **Lemke-Howson aussi rapide jusqu'à ~10×10** ; réseau ≤ 3× plus rapide à partir de ~15×15 (CPU) ; solveur toujours exact | `fig_exp6_timing.png` | 1 |
| 14 | Limites et conclusion | 3 graines, 30 époques, CPU ; exemple 3×3 du TP échoue ; réseau ≠ équilibre exact sans vérification ; perspectives | | 1 |
| D | **Démonstration** (interface) | voir ci-dessous | `streamlit run scripts/app.py` | 3 |

## Script de démonstration (3 min)
1. *Jeu prédéfini* `battle_of_sexes` → « Résoudre et comparer » : 3 équilibres exacts ; le réseau en renvoie un (pur), poli-exact.
2. *Jeu prédéfini* `tp_example_3x3` (l'exemple du TP) → **le réseau se trompe** (écart ≈ 0,022) et le polissage échoue : montrer que l'interface l'affiche honnêtement (statut « échec »).
3. *Jeu aléatoire* 8×8, graine 3 → solveur (Lemke-Howson, liste partielle) vs réseau : écart et temps.
4. *Saisie manuelle* : entrer une matrice invalide (`1 2` / `3`) → message d'erreur, pas de plantage.
Plan B sans navigateur : `python scripts/solve_game.py --game tp_example_3x3`.

## Questions probables (réponses prêtes)
1. **Pourquoi pas une perte sur les valeurs comme la thèse ?** La valeur n'est unique que pour les jeux à somme nulle, l'équilibre de référence de Lemke-Howson dépend de l'étiquette abandonnée (p.32), et un non-équilibre peut avoir les bonnes valeurs ; on mesure donc l'écart de Nash.
2. **Le réseau trouve-t-il un équilibre exact ?** Non : sortie brute = approximation (écart moyen 0,005 sur tailles vues). Seul le polissage vérifié donne un équilibre exact (95 % → 69 % selon la taille).
3. **Pourquoi un réseau équivariant ?** Renommer les stratégies ne change pas le jeu ; les convolutions 3×3 supposent un voisinage sans signification ici. Nombre de paramètres indépendant de (m,n).
4. **Gère-t-on les équilibres multiples ?** Oui : liste stockée, perte au plus proche équilibre connu, évaluation par écart de Nash valable pour tout équilibre.
5. **Pourquoi le réseau n'est-il pas plus rapide ?** Lemke-Howson est très efficace pour ces tailles ; l'avantage du réseau (≤ 3×) n'apparaît qu'à partir de ~15×15, sur CPU, et sans garantie d'exactitude.
6. **Que se passe-t-il pour de grandes tailles non vues ?** Dégradation (0,013 à 0,032 selon la perte à 15–40) ; BiCNN dépasse même l'uniforme ; la fiabilité du polissage baisse à ~69 %.
7. **Les résultats sont-ils significatifs ?** 3 graines et intervalles de confiance bootstrap (`results/phase5/main_model_bootstrap_ci.csv`) ; petits effectifs pour 15–40, donc intervalles larges.
8. **Pourquoi Fischer-Burmeister alors que Lemke-Howson existe ?** Le sujet demande une résolution par optimisation du système d'indifférence ; P2 en est la forme sans énumération ; non convexe donc non fiable à 100 %.
9. **Quelles limites assumez-vous ?** Entraînement court, CPU, pas de réglage d'hyperparamètres, listes d'équilibres partielles pour les grandes tailles.
10. **Qu'avez-vous repris de la thèse ?** Entrée à deux canaux, deux branches, pooling global + softmax, génération taille×distribution, idée de raffinement par solveur ; adaptés : perte, données, polissage, métrique.
