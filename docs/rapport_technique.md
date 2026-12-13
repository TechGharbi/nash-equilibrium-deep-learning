# Prédiction de l'équilibre de Nash en stratégies mixtes — rapport technique

Tous les chiffres de ce document proviennent de l'exécution du code du projet (dossier `results/`). Les pages de la thèse citées sont les
**numéros imprimés** de : D. Wu, *Solving Some Nonlinear Optimization Problems with Deep Learning*, Univ. Paris-Saclay, 2023 (page PDF = imprimée + 1).

## 1. Problème et formalisation
Jeu bimatrice `(A, B)`, `A, B ∈ R^{m×n}` (gains de J1 et J2), stratégies mixtes `x ∈ Δ_m`, `y ∈ Δ_n`, gains espérés `u1 = xᵀAy`, `u2 = xᵀBy`.
`(x*, y*)` est un **équilibre de Nash** si chaque joueur joue une meilleure réponse (Déf. 3.1, p.34), ce qui équivaut à : `x_i > 0 ⇒ (Ay)_i = max_k (Ay)_k` et `y_j > 0 ⇒ (Bᵀx)_j = max_l (Bᵀx)_l`.

**Indifférence au support.** Pour un support `(I, J)` : `Σ_{j∈J} a_ij y_j = u` (i∈I), `Σ_{i∈I} b_ij x_i = v` (j∈J), `Σx = Σy = 1`, `x_I, y_J > 0`, **et** `(Ay)_i ≤ u` (i∉I), `(Bᵀx)_j ≤ v` (j∉J).
La formulation (3.5) de la thèse (p.35) n'énonce pas les conditions hors support ; elles sont indispensables et sont vérifiées dans notre code.
Pour `|I| = |J| = k` le système est carré ; un jeu non dégénéré (Déf. 3.2, p.35) a un nombre **impair** d'équilibres (théorème de Wilson, vérifié empiriquement : 100 % des jeux aléatoires non dégénérés testés).

**Écart de Nash** (métrique principale) : `ε(x,y) = max( max_i (Ay)_i − xᵀAy , max_j (Bᵀx)_j − xᵀBy ) ≥ 0`, nul ssi équilibre ; normalisé par l'étendue des gains de chaque joueur.
Les équilibres sont invariants par transformation affine positive des gains de chaque joueur ; tous les gains sont donc normalisés dans [0, 1].

**Multiplicité.** Un jeu a en général plusieurs équilibres. Conséquences : (i) on stocke la liste des équilibres connus et un indicateur d'exhaustivité ;
(ii) la perte et l'évaluation reposent sur `ε` (valable pour tout équilibre) et, pour la perte supervisée, sur le **minimum** sur les équilibres connus ;
(iii) la comparaison solveur/réseau ne suppose jamais une « solution unique ».

## 2. Partie I — résolution par optimisation
| méthode | idée | rôle |
|---|---|---|
| **P1** énumération des supports | pour chaque support, système d'indifférence résolu par moindres carrés sous bornes (BVLS, convexe), puis test hors support | **tous** les équilibres d'un jeu non dégénéré ; `C(m+n, m) − 1` supports (184 755 pour 10×10, ≈ 1,4·10¹¹ pour 20×20) |
| **P2** Fischer-Burmeister | `ψ(a,b) = a + b − √(a²+b²)` transforme la complémentarité en système carré de `m+n+2` équations, minimisé par Levenberg-Marquardt (jacobien analytique), départs multiples | sans énumération ; non convexe, peut échouer (échec reporté) |
| Lemke-Howson | pivotage complémentaire (devoir maison, version exacte en rationnels ; version flottante dans le package) | référence rapide, un équilibre par étiquette |

Validation (Phase 2) : tous les équilibres connus des jeux classiques retrouvés (écart ≤ 1e-15) ; 328 jeux aléatoires de 2×2 à 7×7 : nombre d'équilibres impair dans 100 % ;
**aucun faux équilibre** renvoyé par P2 ni par Lemke-Howson ; P2 trouve au moins un équilibre dans 75 % à 100 % des jeux selon la taille (30 départs).

## 3. Données (Phase 3)
20 841 jeux, générés de façon reproductible (une graine par jeu), doublons supprimés avant découpage 80/10/10 stratifié.
`seen` : tailles {2,3,4,6}² × 4 distributions d'entraînement (uniform, normal, poisson, covariant) — 16 000 jeux ; palliers de test jamais vus : taille 5 (900), tailles 7–10 (500), 15–40 (200),
5 distributions inconnues (zero_sum, coordination, integer, covariant ρ=−0,5 et 0,9 ; 3 200), jeux à équilibres analytiques (41).
Étiquetage : énumération complète des supports si ≤ 5 000 supports, sinon Lemke-Howson (liste **partielle**, marquée `complete=False`). Jeux dégénérés (23 % de poisson, 52,5 % de integer) marqués et traités comme incomplets.
Contrôle qualité : chaque équilibre stocké est re-vérifié (0 invalide, 0 doublon, 0 violation de parité).

## 4. Partie II — réseaux
* **BiCNN** (réplique, thèse §3.3 p.36-38, Table 3.1 p.44) : entrée `(2, m, n)`, CNN partagé + une branche par joueur, pooling global, softmax. Hypothèse d'implémentation : pooling par moyenne (non précisé).
* **EquiNet** (adaptation proposée, hors thèse) : couches équivariantes aux permutations des stratégies (moyenne et **max** de ligne/colonne), mêmes paramètres pour toute taille. Equivariance vérifiée par test.
* **Pertes** : `gap` (regret de Nash lissé `τ·logsumexp(u/τ) − u(x,y)`, sans étiquette) ; `gap_sup` (+ KL au plus proche équilibre connu, jeux à liste complète) ; `value` (perte de la thèse sur les valeurs, Eq. 3.8, p.37).
  **Remarque** : la thèse (p.38) justifie la perte sur les valeurs par l'unicité de la valeur optimale ; elle n'est garantie que pour les jeux à somme nulle, et même alors un profil qui n'est pas un équilibre peut annuler la perte
  (test `test_value_loss_of_the_thesis_can_be_zero_for_a_non_equilibrium`, Matching Pennies). De plus, l'équilibre de référence de Lemke-Howson dépend de l'étiquette abandonnée (p.32).
* Entraînement : AdamW, cosinus, 30 époques, lots de même taille, permutations aléatoires, 3 graines.

## 5. Résultats (écart de Nash moyen ; moyenne ± écart-type sur 3 graines ; profil uniforme en référence)
| tailles de test | EquiNet+gap_sup | EquiNet+gap | BiCNN+gap_sup | BiCNN+perte thèse | uniforme |
|---|---|---|---|---|---|
| vues (2,3,4,6) | 0,0050 ± 0,0003 | 0,0070 ± 0,0006 | 0,0242 | 0,0654 | 0,2289 |
| 5 (jamais vue) | 0,0074 ± 0,0004 | 0,0094 ± 0,0009 | 0,0321 | 0,0775 | 0,2111 |
| 7 à 10 | 0,0109 ± 0,0007 | 0,0110 ± 0,0006 | 0,0834 | 0,1310 | 0,1471 |
| 15 à 40 | 0,0319 ± 0,0042 | 0,0127 ± 0,0013 | 0,1342 | 0,1053 | 0,0886 |

* **Polissage** (support deviné par le réseau, système d'indifférence exact, vérification) : équilibre exact obtenu pour 95 % (tailles vues), 93 % (taille 5), 88 % (7–10), 69 % (15–40) des jeux (EquiNet+gap_sup).
* **Robustesse (Exp. 5)** : distributions les plus difficiles : zero_sum (écart 0,0214, polissage 80 %) et covariant ρ=−0,5 (0,0122) ; coordination et covariant ρ=0,9 : ≈ 0,002.
* **Temps (Exp. 6, CPU 1 cœur)** : Lemke-Howson (1 étiquette) / réseau en lot : 0,25 / 0,23 ms (5×5), 0,74 / 0,76 ms (10×10), 3,6 / 1,6 ms (20×20), 19,1 / 6,4 ms (40×40). Avantage du réseau ≤ 3×, à partir de ~15×15 ; non testé sur GPU.
* **Jeux classiques** : Matching Pennies, dilemme du prisonnier, pierre-feuille-ciseaux, coordination, zéro-somme cyclique : prédictions exactes. **Exemple 3×3 du sujet de TP** : prédiction brute à `ε = 0,022`, polissage impossible.
* Proximité aux équilibres connus (jeux à liste complète) : 81,5 % des prédictions d'EquiNet+gap_sup sont à moins de 0,05 (variation totale) d'un équilibre connu, contre 10,6 % pour BiCNN avec la perte de la thèse ; 4,2 % des prédictions ont `ε < 0,01` mais sont à plus de 0,10 de tout équilibre connu (équilibres approchés).

## 6. Éléments repris de la thèse / adaptations
| élément | référence | statut |
|---|---|---|
| entrée à 2 canaux, deux branches, pooling global + softmax | ch. 3, p.36-38 | repris (BiCNN, baseline) |
| architecture détaillée | Table 3.1, p.44 | repris |
| génération par tailles × distributions | p.38-40 (Alg. 1) | adapté : jeux fixes, découpages, tailles/distributions tenues à l'écart |
| perte sur les valeurs | Eq. 3.8, p.37 | baseline seulement (limites ci-dessus) |
| raffinement par un solveur | §3.5.5, p.51-52 | idée reprise, algorithme propre (polissage par supports devinés) |
| perte de type résidu sans étiquette ; contraintes par construction | CCGnet, Eq. 6.18-6.19, p.108-109 | adapté : écart de Nash, softmax |
| métrique de résidu, comparaison aux solveurs | Eq. 6.26, p.112 ; discussion p.118 | adapté (écart de Nash ; protocole de temps) |
| MAPE sur les valeurs | Eq. 3.16, p.48 (dénominateur `v̂`, probablement `v*`) | non retenu comme métrique principale |

## 7. Limites
Entraînement court (30 époques), 3 graines, pas de réglage d'hyperparamètres, CPU ; effectifs limités pour 15–40 (40 jeux par taille) ; listes d'équilibres partielles hors petites tailles ;
une sortie brute de réseau n'est jamais un équilibre exact (seul le polissage vérifié l'est) ; le réseau est plus fiable pour les tailles proches de l'entraînement.
Perspectives : entraînement plus long/GPU avec des tailles plus grandes dans le jeu d'entraînement ; raffinement itératif appris ; évaluation sur d'autres familles de jeux.

## 8. Reproduction
`python scripts/make_dataset.py` → `python scripts/train.py --model equi --loss gap_sup --run-dir runs/x` → `python scripts/run_phase5.py eval|timing|report` ; interface : `streamlit run scripts/app.py`.
