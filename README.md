# Nash-equilibrium-deep-learning 
# nashlab : prédiction de l'équilibre de Nash en stratégies mixtes (jeux bimatrices)

Projet de Master : (I) résolution du système d'indifférence au support par optimisation, (II) prédiction par réseau de neurones,
avec comparaison vérifiée mathématiquement. Rapport : `docs/rapport_technique.md` · plan de présentation : `docs/presentation_plan.md`.

## Démarrage rapide
```
pip install -r requirements.txt
python -m pytest -q                                   # tests (les tests PyTorch/Streamlit sont ignorés si absents)
streamlit run scripts/app.py                          # interface (solveur exact vs réseau)
python scripts/solve_game.py --game battle_of_sexes   # même comparaison en ligne de commande (sans navigateur)
```
Kaggle : ajouter `nash_project.zip` comme Dataset, copier le dossier dans `/kaggle/working`, puis lancer les scripts avec `!python`.
Le GPU est utilisé automatiquement par `scripts/train.py` ; `scripts/run_phase5.py timing --device cuda` mesure les temps sur GPU.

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

## Statuts de solution (jamais confondus)
*exact* : produit par un solveur et vérifié · *poli-exact* : prédiction du réseau tirée vers un équilibre exact puis vérifiée ·
*approximatif* : prédiction brute, qualifiée uniquement par son écart de Nash mesuré. Un jeu a en général plusieurs équilibres : l'évaluation
repose sur l'écart de Nash `max(regret J1, regret J2)` (nul ssi équilibre), pas sur la distance à une solution unique.

## Résultats principaux (exécutions réelles ; 3 graines ; écart de Nash moyen, 0 = équilibre exact)
| tailles de test | EquiNet+gap_sup | EquiNet+gap | BiCNN+gap_sup | BiCNN+perte thèse | profil uniforme |
|---|---|---|---|---|---|
| vues (2,3,4,6) | 0,0050 ± 0,0003 | 0,0070 ± 0,0006 | 0,0242 | 0,0654 | 0,2289 |
| 5 (jamais vue) | 0,0074 ± 0,0004 | 0,0094 ± 0,0009 | 0,0321 | 0,0775 | 0,2111 |
| 7 à 10 | 0,0109 ± 0,0007 | 0,0110 ± 0,0006 | 0,0834 | 0,1310 | 0,1471 |
| 15 à 40 | 0,0319 ± 0,0042 | 0,0127 ± 0,0013 | 0,1342 | 0,1053 | 0,0886 |

Polissage (équilibre exact vérifié, EquiNet+gap_sup) : 95 % (tailles vues) → 69 % (15–40). Temps (CPU 1 cœur) : Lemke-Howson aussi rapide que le
réseau jusqu'à ~10×10 ; le réseau est jusqu'à ~3× plus rapide à 40×40. L'exemple 3×3 du sujet de TP n'est PAS résolu par le réseau (écart 0,022).

## Limites
30 époques, 3 graines, pas de réglage d'hyperparamètres, CPU ; 40 jeux par taille pour 15–40 ; listes d'équilibres partielles hors petites tailles ;
temps GPU non mesuré dans l'environnement de développement ; l'interface a été testée automatiquement (Streamlit AppTest) mais son rendu visuel
n'a pas été inspecté dans un navigateur. Détails et références de pages de la thèse : `docs/rapport_technique.md`.
