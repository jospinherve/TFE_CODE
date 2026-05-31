# Clean Output Structure (by experiment)

This folder has been reorganized for reproducibility and faster navigation.

## Top-level folders

- `01_legacy_global/`
  - Historical global/A_Motor experiment outputs.
- `02_feature_selection/`
  - Feature selection experiments (`exp1_*`).
- `03_hyperparameters/`
  - Hyperparameter experiments (`exp2_*`).
- `04_architecture/`
  - Architecture experiments (`exp3_*`).
- `05_extended_pipeline/`
  - Main extended PPMI pipeline outputs (current reference run).
- `99_misc/`
  - Legacy/support artifacts not part of the main reproducible pipeline.

## Main reference outputs (`05_extended_pipeline`)

- `consolidated/`
  - `extended_consolidated_long.csv`
  - `extended_consolidated_wide.csv`
  - `extended_ppmi_visit_workbook.xlsx`
  - `extended_imaging_eligible_patients.csv`
- `baseline_clustering/`
  - `extended_baseline_clustering_comparison.csv`
  - `extended_*_baseline_clusters.csv`
- `longitudinal/`
  - `extended_sustain_methodology_results.csv`
  - `extended_longitudinal_stability.csv`
  - `extended_*_longitudinal_assignments.csv`
- `imaging/`
  - `extended_*_imaging_characterization.csv`
- `models/`
  - `extended_*best_*subtypes_model.npz`
- `configs/`
  - `extended_*_config.json`
- `summary/`
  - `extended_pipeline_summary.json`
  - `extended_pipeline_summary.md`

## Reproducibility

Use `scripts/run_experiments_clean.ps1` from project root to rerun the current pipeline.

The script reruns `scripts/run_ppmi_extended_pipeline.py` and regenerates the structured outputs.
