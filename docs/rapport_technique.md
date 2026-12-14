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
`seen` : tailles {2,3,4,6}² × 4 distributions d'entraînement (uniform, normal, poisson, covariant) — 16 000 jeux ; paliers de test jamais vus : taille 5 (900), tailles 7–10 (500), 15–40 (200),
5 distributions inconnues (zero_sum, coordination, integer, covariant ρ=−0,5 et 0,9 ; 3 200), jeux à équilibres connus (41).
Étiquetage : énumération complète des supports si ≤ 5 000 supports, sinon Lemke-Howson (liste **partielle**, marquée `complete=False`). Jeux dégénérés (23 % de poisson, 52,5 % de integer) marqués et traités comme incomplets.
Contrôle qualité : chaque équilibre stocké est re-vérifié (0 invalide, 0 doublon, 0 violation de parité).

**Jeux connus dans l'apprentissage.** Le sujet demande un ensemble d'apprentissage combinant jeux calculés et jeux existants à équilibres connus. Les 41 jeux connus sont répartis ainsi :
21 en apprentissage (sur-échantillonnés ×20, avec permutations aléatoires), 4 en validation, 16 en test. Règle déterministe (`known_split_code`) :
dilemme du prisonnier, chicken, stag hunt, coordination_3, cyclic_zero_sum_3 et les tirages 0–3 des jeux de coordination diagonaux vont en apprentissage ; le tirage 4 en validation ;
le tirage 5, l'exemple 3×3 du sujet de TP, Matching Pennies, la bataille des sexes, pierre-feuille-ciseaux, von Stengel 3×2, cyclic_zero_sum_5 et **tous les jeux de taille 5** restent en test.
Total d'apprentissage : 12 821 jeux (12 800 générés + 21 connus). Les résultats sur les jeux connus d'apprentissage illustrent l'apprentissage et ne mesurent pas la généralisation ;
parmi les 16 jeux connus de test, 10 appartiennent à une famille présente à l'apprentissage (coordination diagonale, autres tirages) : la généralisation se juge surtout sur les autres paliers.

## 4. Partie II — réseaux
* **BiCNN** (réplique, thèse §3.3 p.36-38, Table 3.1 p.44) : entrée `(2, m, n)`, CNN partagé + une branche par joueur, pooling global, softmax. Hypothèse d'implémentation : pooling par moyenne (non précisé).
* **EquiNet** (adaptation proposée, hors thèse) : couches équivariantes aux permutations des stratégies (moyenne et **max** de ligne/colonne), mêmes paramètres pour toute taille (149 826 paramètres). Equivariance vérifiée par test.
* **Pertes** : `gap` (regret de Nash lissé `τ·logsumexp(u/τ) − u(x,y)`, sans étiquette) ; `gap_sup` (+ KL au plus proche équilibre connu, jeux à liste complète) ; `value` (perte de la thèse sur les valeurs, Eq. 3.8, p.37).
  **Remarque** : la thèse (p.38) justifie la perte sur les valeurs par l'unicité de la valeur optimale ; elle n'est garantie que pour les jeux à somme nulle, et même alors un profil qui n'est pas un équilibre peut annuler la perte
  (test `test_value_loss_of_the_thesis_can_be_zero_for_a_non_equilibrium`, Matching Pennies). De plus, l'équilibre de référence de Lemke-Howson dépend de l'étiquette abandonnée (p.32).
* Entraînement : AdamW, cosinus, 30 époques (GPU), lots de même taille, permutations aléatoires, jeux connus d'apprentissage sur-échantillonnés ×20, 3 graines (2026, 1, 2) ;
  le point de contrôle retenu est celui du meilleur écart de Nash en validation. 4 configurations × 3 graines = 12 modèles.

## 5. Résultats (écart de Nash moyen ; moyenne ± écart-type sur 3 graines ; profil uniforme en référence)
| tailles de test | EquiNet+gap_sup | EquiNet+gap | BiCNN+gap_sup | BiCNN+perte thèse | uniforme |
|---|---|---|---|---|---|
| vues (2,3,4,6) | 0,0052 ± 0,0004 | 0,0069 ± 0,0007 | 0,0243 ± 0,0013 | 0,0773 ± 0,0004 | 0,2289 |
| 5 (jamais vue) | 0,0077 ± 0,0004 | 0,0091 ± 0,0007 | 0,0338 ± 0,0012 | 0,0878 ± 0,0017 | 0,2111 |
| 7 à 10 | 0,0112 ± 0,0007 | 0,0103 ± 0,0006 | 0,0805 ± 0,0021 | 0,1328 ± 0,0043 | 0,1471 |
| 15 à 40 | 0,0300 ± 0,0022 | 0,0140 ± 0,0034 | 0,1281 ± 0,0030 | 0,1161 ± 0,0105 | 0,0886 |

* **Polissage** (support deviné par le réseau, système d'indifférence exact, vérification) : équilibre exact obtenu pour 96 % (tailles vues), 93 % (taille 5), 87 % (7–10), 72 % (15–40) des jeux (EquiNet+gap_sup) ; EquiNet+gap : 92 %, 88 %, 80 %, 71 %.
* **Robustesse (Exp. 5)**, écart de Nash moyen et taux de polissage d'EquiNet+gap_sup (3 graines) :

| distribution | statut | écart | polissage |
|---|---|---|---|
| covariant (ρ=0,5) | vue | 0,0028 | 98 % |
| normal | vue | 0,0050 | 94 % |
| poisson | vue | 0,0051 | 97 % |
| uniform | vue | 0,0076 | 95 % |
| coordination | jamais vue | 0,0027 | 99 % |
| covariant ρ=0,9 | jamais vue | 0,0014 | 99 % |
| integer | jamais vue | 0,0072 | 98 % |
| covariant ρ=−0,5 | jamais vue | 0,0119 | 89 % |
| zero_sum | jamais vue | 0,0206 | 81 % |

  Les cas difficiles sont zero_sum et covariant négatif (conflit d'intérêts marqué) ; les jeux à gains corrélés positivement sont faciles. Avec la perte de la thèse, BiCNN atteint 0,0554 (coordination) à 0,1321 (zero_sum).
* **Temps (Exp. 6, CPU 1 cœur)** : Lemke-Howson (1 étiquette) / réseau en lot : 0,25 / 0,23 ms (5×5), 0,74 / 0,76 ms (10×10), 3,6 / 1,6 ms (20×20), 19,1 / 6,4 ms (40×40). Avantage du réseau ≤ 3×, à partir de ~15×15 ; non testé sur GPU.
  Fischer-Burmeister (1er équilibre) : 1,7 ms (2×2) à 645 ms (20×20) ; énumération complète des supports : 23 ms à 6×6, non réalisable au-delà.
* **Intervalles de confiance bootstrap 95 %** (EquiNet+gap_sup, graine 2026 seule) : tailles vues 0,0053 [0,0045 ; 0,0063] ; taille 5 0,0075 [0,0063 ; 0,0088] ; 7–10 0,0109 [0,0090 ; 0,0130] ;
  15–40 0,0275 [0,0217 ; 0,0334] ; distributions inconnues 0,0090 [0,0083 ; 0,0098] ; jeux connus de test (16 jeux) 0,0004 [0,0000 ; 0,0010]. Les 200 jeux de 15–40 et les 16 jeux connus donnent des intervalles larges.
* **Jeux classiques** (EquiNet+gap_sup, graine 2026) : sur les jeux de **test** (Matching Pennies, bataille des sexes, pierre-feuille-ciseaux, von Stengel 3×2, zéro-somme cyclique 5×5), écart ≤ 1e-5 et équilibre exact après polissage.
  **Exemple 3×3 du sujet de TP** (jeu de test, absent de l'apprentissage) : prédiction brute `x = (0,222 ; 0,029 ; 0,749)`, `y = (0,674 ; 0,001 ; 0,325)` contre l'équilibre exact `x = (0,25 ; 0 ; 0,75)`, `y = (2/3 ; 0 ; 1/3)` ;
  écart brut 0,0055 (donc **pas** un équilibre exact), équilibre exact retrouvé par polissage. Un seul jeu et une seule graine : aucune conclusion statistique.
  Dilemme du prisonnier, chicken, stag hunt, coordination_3 et zéro-somme cyclique 3×3 sont des jeux d'**apprentissage** (prédictions exactes, sans valeur de généralisation).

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
Entraînement court (30 époques), 3 graines, pas de réglage d'hyperparamètres ; entraînement sur GPU mais temps d'inférence mesurés uniquement sur CPU (1 cœur) ; effectifs limités pour 15–40 (40 jeux par taille) ;
listes d'équilibres partielles hors petites tailles ; seulement 21 jeux connus en apprentissage et 16 en test ; intervalles bootstrap calculés sur une seule graine ;
une sortie brute de réseau n'est jamais un équilibre exact (seul le polissage vérifié l'est, 72 % à 15–40) ; le réseau est plus fiable pour les tailles proches de l'entraînement.
Perspectives : entraînement plus long avec des tailles plus grandes dans le jeu d'entraînement ; raffinement itératif appris ; évaluation sur d'autres familles de jeux.

## 8. Reproduction
`python scripts/make_dataset.py` → `python scripts/train.py --model equi --loss gap_sup --run-dir runs/equi_gap_sup` (puis les 3 autres configurations et les graines 1, 2 dans `runs/seeds/`) →
`python scripts/run_phase5.py eval|timing|report` ; interface : `streamlit run scripts/app.py` ; tests : `python -m pytest -q` (131 tests).