**TFE_Code — Pipeline d'analyse et notebooks**

Résumé
------
Dépot pour le travail de fin d'études (TFE) — pipeline d'analyse, notebooks et scripts pour l'exploration, l'entraînement et la validation de modèles (flux, normalisation, analyses longitudinales et imagerie).

Structure principale
-------------------
- **config.yaml**: configuration globale du projet. Voir [config.yaml](config.yaml)
- **requirements.txt**: dépendances Python. Voir [requirements.txt](requirements.txt)
- **notebooks/**: notebooks de démonstration et d'analyse (exploration, entraînement, analyses étendues)
- **scripts/**: scripts utilitaires et d'exécution (ex. run_ppmi_extended_pipeline.py, train_best_normalizing_flow.py)
- **outputs/**: résultats produits (modèles, tableaux de scores, statistiques, figures)

Notebooks clés
---------------
- 01_data_exploration
- 02_sustain_phase
- 03_flow_training
- 04_systematic_exploration
- 05_verify_extended_fusion
- 06_optimized_fusion

Installation rapide
-------------------
1. Créez et activez un environnement virtuel (Windows PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Vérifiez ou modifiez la configuration dans [config.yaml](config.yaml) selon votre environnement.

Utilisation
----------
- Pour reproduire le pipeline principal (exemple):

```powershell
python scripts/run_ppmi_extended_pipeline.py
```

- Pour entraîner le meilleur normalizing flow (exemple):

```powershell
python scripts/train_best_normalizing_flow.py
```

Sorties
-------
Les résultats sont stockés sous le dossier outputs/. Exemples importants:
- outputs/flow_diagnostics/ : modèles et scores de qualité
- outputs/sustain_results/ : résultats d'analyses longitudinales et pipelines étendus

Conseils et notes
-----------------
- Lancer les notebooks dans l'ordre si vous suivez l'analyse (01 → 06).
- Les scripts peuvent prendre du temps et nécessitent des ressources GPU pour l'entraînement.
- Si vous avez des problèmes d'environnement, essayez d'isoler les versions via un environnement conda ou virtualenv.

Contribuer
---------
- Ouvrez une issue pour proposer des améliorations ou signaler des bugs.
- Soumettez des pull requests claires et ciblées.

Licence
-------
Proposez une licence (par défaut : MIT) ou précisez la licence souhaitée dans le dépôt.

Contact
-------
Pour toute question, ajoutez une issue ou contactez l'auteur du projet.
