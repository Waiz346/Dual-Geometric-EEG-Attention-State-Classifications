# Dual Geometric EEG Attention State Classifications

Author: Wai Yan Ching (25WMR09629)  
Programme: Bachelor in Data Science (Honours) (RDS)  
Course: BMCS3414 Project II  
Supervisor: Assoc. Prof. Dr. Goh Ching Pang  

This repository contains the source code, raw EEG dataset, automated tests, and verified outputs for a five-participant leave-one-subject-out (LOSO) study of three-class attention state classification (Focused, Unfocused, Drowsy). The pipeline combines Oracle Approximating Shrinkage (OAS) Riemannian tangent descriptors with band log10-variance features in Euclidean and Poincare prototype neural classifiers, evaluated under zero-calibration and 120 s session-calibration protocols.

## Repository layout

| Path | Contents |
| --- | --- |
| `EEG Data/` | All 34 raw MATLAB recordings (`eeg_record1.mat` to `eeg_record34.mat`) from Aci et al. (2019). |
| `project_code/01_eda_and_preprocessing/` | Exploratory data analysis (Chapter 3), signal filtering, duration checks, calibration drift audits, and PowerShell launchers. |
| `project_code/02_models_and_training/` | Fold-isolated nested LOSO training (`loso_training_pipeline.py`), participant-shard runner (`run_loso_shards.py`), and PowerShell launcher. |
| `project_code/03_evaluation/` | Research Objective 1 to 3 contrasts (`objective_evaluation.py`), multinomial logistic regression baseline and seed consistency (`baseline_and_consistency.py`), and Chapter 4 tables and figures (`results_tables_and_figures.py`). |
| `project_code/04_visualisation/` | Saved-prediction white-box trajectory visualiser (`classification_visualiser.py`) plus supplementary prototype animation scripts and notebooks. |
| `project_code/05_tests/` | Automated unit and integration tests (53 tests covering filtering, boundary exclusion, fold isolation, parameter parity, Poincare ball bounds, objective contrasts, and visualiser checks). |
| `eda_outputs/` | Verified Chapter 3 figures (Figures 3.2 to 3.10), CSV measurements, and SHA-256 manifest. |
| `training_results/` | Primary manifest and summary, one saved held-out fit (`subject_1`) for immediate visualiser testing, offline HTML5/MP4/PNG process exports, and baseline/consistency results. |
| `evaluation_results/` | Verified `objective_results.json`, `results_tables.json`, and Chapter 4 figures (Figures 4.2 to 4.6). |
| `requirements.txt` | Python package requirements for the full pipeline. |

## Prerequisites and installation

1. Install Python 3.11, 3.12, or 3.13 (tested with Python 3.12 and 3.13 on Windows).
2. Clone this repository and move into the repository root:

```bash
git clone https://github.com/Waiz346/Dual-Geometric-EEG-Attention-State-Classifications.git
cd Dual-Geometric-EEG-Attention-State-Classifications
```

3. Create and activate a virtual environment, then install the dependencies:

On Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

If you plan to train on an NVIDIA GPU, install a CUDA-enabled PyTorch wheel matching your CUDA version from https://pytorch.org/get-started/locally/ before installing the remaining packages.

4. Add the modular source directories to `PYTHONPATH` so cross-module imports resolve from the repository root:

On Windows (PowerShell):

```powershell
$env:PYTHONPATH = "project_code\01_eda_and_preprocessing;project_code\02_models_and_training;project_code\03_evaluation;project_code\04_visualisation;project_code\05_tests"
```

On macOS or Linux:

```bash
export PYTHONPATH="project_code/01_eda_and_preprocessing:project_code/02_models_and_training:project_code/03_evaluation:project_code/04_visualisation:project_code/05_tests"
```

## Step-by-step execution guide

Run all commands below from the repository root with your virtual environment activated and `PYTHONPATH` set.

### Step 1: Verify the installation with the test suite

Run all 53 automated unit and integration tests:

```bash
python -m unittest discover -s project_code/05_tests -p "test_*.py" -v
```

Every test should pass (`Ran 53 tests ... OK`).

### Step 2: Run Chapter 3 EDA and signal checks

Run a fast single-record verification check against `EEG Data/eeg_record3.mat`:

```bash
python project_code/01_eda_and_preprocessing/eda_pipeline.py --check --data-dir "EEG Data" --output eda_outputs_check
```

To inspect the full EDA plan without overwriting existing files:

```bash
python project_code/01_eda_and_preprocessing/eda_pipeline.py --plan --data-dir "EEG Data"
```

To regenerate all nine Chapter 3 figures and measurement tables into a new output directory:

```bash
python project_code/01_eda_and_preprocessing/eda_pipeline.py --run --data-dir "EEG Data" --output eda_outputs_rerun
```

On Windows, you can also use the PowerShell launcher:

```powershell
.\project_code\01_eda_and_preprocessing\run_eda.ps1 -Action check
```

### Step 3: Run a fast smoke check of the LOSO training pipeline

Inspect the frozen experimental plan (no training):

```bash
python project_code/02_models_and_training/loso_training_pipeline.py --plan
```

Run a bounded smoke check to confirm end-to-end feature extraction, training, evaluation, and visualiser export on CPU:

```bash
python project_code/02_models_and_training/loso_training_pipeline.py --smoke --device cpu --threads 4 --output training_results_smoke
```

### Step 4: Run the full LOSO training matrix (optional)

The repository already includes verified summary metrics and evaluation outputs. To reproduce the full primary study (120 outer LOSO fits and 480 inner validation fits across 5 participants, 3 seeds, 4 models, and 2 calibration conditions):

Single-process execution (CPU or CUDA):

```bash
python project_code/02_models_and_training/loso_training_pipeline.py --run --device cuda --threads 4 --output training_results_full --resume
```

Replace `--device cuda` with `--device cpu` if no GPU is available.

Parallel participant-sharded execution on CPU (3 concurrent participant workers, 4 threads each):

```bash
python project_code/02_models_and_training/run_loso_shards.py
```

### Step 5: Compute objective contrasts, baselines, and Chapter 4 figures

After a complete primary training run has produced all 120 outer fits in `training_results/primary/`, regenerate the objective evaluation report:

```bash
python project_code/03_evaluation/objective_evaluation.py --results training_results/primary --output evaluation_results
```

Run the fold-matched multinomial logistic regression baseline (Amendment A1) and between-seed decision consistency analysis (Amendment A2):

```bash
python project_code/03_evaluation/baseline_and_consistency.py --primary training_results/primary --output training_results/baselines_and_consistency --data-dir "EEG Data"
```

Generate `results_tables.json` and Figures 4.2 to 4.6:

```bash
python project_code/03_evaluation/results_tables_and_figures.py
```

### Step 6: View or regenerate the white-box classification visualiser

To view the pre-generated offline interactive visualiser immediately without running any code, open either file in a web browser:

- `training_results/primary/classification_process/zero_calibration/record_3.html`
- `training_results/primary/classification_process/calibrated/record_3.html`

Static PNG summaries (`record_3.png`) and MP4 animations (`record_3.mp4`) are stored in the same folders.

To regenerate the visualiser exports from the saved held-out fit (`subject_1`, `record_3`):

```bash
python project_code/04_visualisation/classification_visualiser.py --run-dir training_results/primary/zero_calibration/fused_poincare/seed_2026/subject_1 --output training_results/visualiser_rerun --record 3
```

## Notes on supplementary files

`project_code/04_visualisation/trajectory_animation.py`, `whitebox.py`, and the `.ipynb` notebooks in `04_visualisation/` are exploratory prototype visualisations from earlier development iterations. They are kept for reference and are separate from the main reproducible pipeline in Steps 1 to 6.

## Dataset attribution

The 34 EEG recordings in `EEG Data/` are from Aci, C. I., Kaya, M., and Mishchenko, Y. (2019), "Distinguishing mental attention states of humans via an EEG-based passive BCI using machine learning methods", Expert Systems with Applications, 134, 153-166.
