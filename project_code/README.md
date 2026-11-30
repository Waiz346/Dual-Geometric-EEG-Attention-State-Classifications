# Dual-Geometric EEG Attention State Classification Codebase

Source code, execution launchers, and automated tests for the five-participant leave-one-subject-out (LOSO) EEG study are organised into five numbered directories.

## Directory structure

### 1. [`01_eda_and_preprocessing/`](01_eda_and_preprocessing/)
Exploratory data analysis (Chapter 3) and signal filtering, duration, and calibration audits on the seven author-confirmed Emotiv storage channels (`ED_F7`, `ED_F3`, `ED_P7`, `ED_O1`, `ED_O2`, `ED_P8`, `ED_AF4`):
- `eda_pipeline.py`: End-to-end descriptive EDA and signal audit runner exporting Figures 3.2 to 3.10 to `eda_outputs/`.
- `baseline_eda.py` and `eda_config.py`: Baseline waveform, covariance conditioning, class-count, and scaling audits.
- `preprocessing_eda.py` and `preprocessing_eda.ipynb`: Raw MATLAB (`o.data`) loading, causal filtering, and OAS descriptor utilities.
- `signal_analysis.py` and `plot_signal_report.py`: 50 Hz notch attenuation, window-overlap correlation, and calibration drift analysis.
- `run_eda.ps1`, `run_signal_analysis.ps1`, `requirements-eda.txt`, and `requirements-signal-analysis.txt`: PowerShell launchers and pinned dependency lists.

### 2. [`02_models_and_training/`](02_models_and_training/)
Fold-isolated LOSO dual-branch (OAS Riemannian tangent plus band `log10`-variance) Euclidean and Poincare prototype neural training:
- `loso_training_pipeline.py`: Nested LOSO training runner (120 outer fits and 480 inner validation fits across zero-calibration and 120 s session calibration), writing `training_results/` and `feature_cache/`.
- `run_loso_shards.py` and `run_loso_training.ps1`: Participant-shard orchestration and PowerShell execution launchers.
- `requirements-training.txt`: Pinned scientific and neural library versions.

### 3. [`03_evaluation/`](03_evaluation/)
Research Objective 1 to 3 contrast evaluation, linear baseline and seed-consistency benchmarks, and Chapters 4 and 5 tables and figures:
- `objective_evaluation.py`: Computes paired participant contrasts for Research Objectives 1, 2, and 3.
- `baseline_and_consistency.py`: Runs fold-matched multinomial logistic regression (Amendment A1) and between-seed decision consistency (Amendment A2).
- `results_tables_and_figures.py`: Generates `results_tables.json` and Figures 4.2 to 4.6 in `evaluation_results/`.

### 4. [`04_visualisation/`](04_visualisation/)
Deterministic saved-prediction trajectory visualisers:
- `classification_visualiser.py`: Verifies stored probability, distance, and entropy identities and exports interactive offline HTML5 (`index.html`), MP4 (`record_3.mp4`), and static summary frame (`record_3.png`, Figure 4.1).
- `trajectory_animation.py`, `trajectory_animation.ipynb`, `latent_trajectory_demo.ipynb`, `prototype_trajectory_demo.ipynb`, and `whitebox.py`: Trajectory animation notebooks and helper routines.

### 5. [`05_tests/`](05_tests/)
Automated unit and integration test suites verifying causal filtering, boundary exclusion, fold isolation, parameter parity, Poincare ball norm bounds, objective contrasts, and visualiser accuracy:
- `test_loso_training_pipeline.py`: Core pipeline, fold isolation, calibration boundary, and architecture parity tests.
- `test_objective_evaluation.py`: Objective contrast and confusion-matrix aggregation tests.
- `test_classification_visualiser.py`: Saved-fit visualiser verification tests.
- `test_eda_pipeline.py`, `test_baseline_eda.py`, and `test_signal_analysis.py`: EDA pipeline, tangent map, and signal analysis tests.
