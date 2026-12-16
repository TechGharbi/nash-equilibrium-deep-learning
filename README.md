# Nash-equilibrium-deep-learning 
# nashlab : prédiction de l'équilibre de Nash en stratégies mixtes (jeux bimatrices)

Projet de Master : (I) résolution du système d'indifférence au support par optimisation, (II) prédiction par réseau de neurones,
avec comparaison vérifiée mathématiquement. Rapport : `docs/rapport_technique.md` · plan de présentation : `docs/presentation_plan.md`.

## Démarrage rapide
```
pip install -r requirements.txt
python -m pytest -q                                   # tests (131 passent ; les tests PyTorch/Streamlit sont ignorés si absents)
streamlit run scripts/app.py                          # interface (solveur exact vs réseau)
python scripts/solve_game.py --game battle_of_sexes   # même comparaison en ligne de commande (sans navigateur)
```
Kaggle : ajouter `nash_project.zip` comme Dataset, copier le dossier dans `/kaggle/working`, puis lancer les scripts avec `!python`.
Le GPU est utilisé automatiquement par `scripts/train.py` ; `scripts/run_phase5.py timing --device cuda` mesure les temps d'inférence sur GPU.

<p align="center">
  <img src="docs/figures/interface_app.png" alt="Image du app" width="800">
</p>

## Reproduction complète
```
python scripts/make_dataset.py                        # dataset (résumable : relancer jusqu'à « status: complete »)
python scripts/check_dataset.py                       # contrôle qualité
python scripts/train.py --model equi --loss gap_sup --seed 2026 --run-dir runs/equi_gap_sup
#   idem : equi/gap -> runs/equi_gap ; bicnn/gap_sup -> runs/bicnn_gap_sup ; bicnn/value -> runs/bicnn_value
#   graines 1 et 2 : --seed 1|2 --no-resume --run-dir runs/seeds/<nom>_s1|_s2
python scripts/run_phase5.py eval                     # (relancer jusqu'à « eval complet »)
python scripts/run_phase5.py report
```

## Architecture
```
config/default.yaml            toutes les tolérances, tailles, distributions, hyperparamètres (rien en dur)
src/nashlab/
  core/         écart de Nash, vérification des contraintes, types
  games/        Module 1 : générateur (7 distributions), jeux classiques/analytiques, normalisation
  solvers/      Module 2 : énumération des supports (BVLS), Fischer-Burmeister, Lemke-Howson, polissage
  data/         Module 3 : étiquetage, découpages, shards .npz, contrôle qualité, lots (NumPy/PyTorch)
  models/       Module 4 : BiCNN (réplique de la thèse), EquiNet (adaptation équivariante)
  training/     Module 4 : pertes (gap, gap_sup, value), entraînement, checkpoints
  evaluation/   Module 5 : métriques, agrégation multi-graines, intervalles de confiance
  app/          Module 6 : couche de service + figures de l'interface
scripts/        make_dataset, check_dataset, train, eval_model, run_phase5, solve_game, app, phase2_validation
tests/          pytest (solveurs, données, modèles, pertes, entraînement, évaluation, interface)
data/ runs/ results/ docs/    données générées, modèles entraînés, résultats (CSV/figures), documents
```

## Données d'apprentissage
L'ensemble d'apprentissage combine (i) des jeux aléatoires dont les équilibres sont **calculés** par nos solveurs (16 tailles × 4 distributions)
et (ii) des jeux **existants à équilibres connus** (classiques et familles analytiques). Les 41 jeux connus sont répartis :
**21 en apprentissage** (sur-échantillonnés ×20, avec permutations aléatoires), **4 en validation**, **16 en test**.
Restent exclusivement en test : l'exemple 3×3 du sujet de TP, Matching Pennies, la bataille des sexes, pierre-feuille-ciseaux, von Stengel 3×2,
cyclic_zero_sum_5 et tous les jeux de taille 5. Total : 12 821 jeux d'apprentissage (12 800 générés + 21 connus).

## Statuts de solution (jamais confondus)
*exact* : produit par un solveur et vérifié · *poli-exact* : prédiction du réseau tirée vers un équilibre exact puis vérifiée ·
*approximatif* : prédiction brute, qualifiée uniquement par son écart de Nash mesuré. Un jeu a en général plusieurs équilibres : l'évaluation
repose sur l'écart de Nash `max(regret J1, regret J2)` (nul ssi équilibre), pas sur la distance à une solution unique.

## Résultats principaux (exécutions réelles ; 3 graines ; écart de Nash moyen ± écart-type entre graines, 0 = équilibre exact)
| tailles de test | EquiNet+gap_sup | EquiNet+gap | BiCNN+gap_sup | BiCNN+perte thèse | profil uniforme |
|---|---|---|---|---|---|
| vues (2,3,4,6) | 0,0052 ± 0,0004 | 0,0069 ± 0,0007 | 0,0243 ± 0,0013 | 0,0773 ± 0,0004 | 0,2289 |
| 5 (jamais vue) | 0,0077 ± 0,0004 | 0,0091 ± 0,0007 | 0,0338 ± 0,0012 | 0,0878 ± 0,0017 | 0,2111 |
| 7 à 10 | 0,0112 ± 0,0007 | 0,0103 ± 0,0006 | 0,0805 ± 0,0021 | 0,1328 ± 0,0043 | 0,1471 |
| 15 à 40 | 0,0300 ± 0,0022 | 0,0140 ± 0,0034 | 0,1281 ± 0,0030 | 0,1161 ± 0,0105 | 0,0886 |

Polissage (équilibre exact vérifié, EquiNet+gap_sup) : 96 % (tailles vues) → 72 % (15–40). Temps (CPU 1 cœur) : Lemke-Howson aussi rapide que le
réseau jusqu'à ~10×10 ; le réseau est jusqu'à ~3× plus rapide à 40×40.
Exemple 3×3 du sujet de TP (jeu de test, jamais vu à l'entraînement ; EquiNet+gap_sup, graine 2026) : prédiction brute à écart 0,0055 (pas un équilibre
exact), équilibre exact obtenu après polissage. Un seul jeu et une seule graine : ce n'est pas une mesure statistique.

## Limites
30 époques, 3 graines, pas de réglage d'hyperparamètres ; entraînement sur GPU, temps d'inférence mesurés uniquement sur CPU (1 cœur), temps GPU non mesuré ;
40 jeux par taille pour 15–40 ; listes d'équilibres partielles hors petites tailles ; seulement 21 jeux connus en apprentissage et 16 en test (intervalles larges) ;
l'interface a été testée automatiquement (Streamlit AppTest) mais son rendu visuel n'a pas été inspecté dans un navigateur.
Détails et références de pages de la thèse : `docs/rapport_technique.md`.
