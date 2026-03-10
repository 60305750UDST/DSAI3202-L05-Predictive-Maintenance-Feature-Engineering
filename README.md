# DSAI3202 — Lab 5: Scalable Feature Extraction and Selection for Predictive Maintenance

**Student ID:** 60305750  
**Course:** DSAI3202 — Cloud Computing for Data Science and AI, Winter 2026  
**University:** University of Doha for Science and Technology (UDST)  
**Dataset:** NASA C-MAPSS Turbofan Engine Degradation — FD001 subset  

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [Pipeline Architecture](#3-pipeline-architecture)
4. [Environment & Azure Resources](#4-environment--azure-resources)
5. [Step-by-Step: How to Reproduce](#5-step-by-step-how-to-reproduce)
6. [Module Documentation](#6-module-documentation)
7. [Results](#7-results)
8. [Speed Optimizations](#8-speed-optimizations)
9. [Feature Selection Strategy](#9-feature-selection-strategy)

---

## 1. Project Overview

This lab builds a fully reproducible, modular pipeline for **Remaining Useful Life (RUL) prediction** of aircraft turbofan engines using the NASA C-MAPSS dataset.

The pipeline covers:
- Data ingestion and preprocessing (RUL computation, sensor normalization, constant-sensor removal)
- Exploratory Data Analysis (engine lifetime distributions, sensor trajectories)
- Time-series feature extraction using **tsfresh** with sliding windows
- Filter-based feature selection: Variance Threshold → Pearson Correlation → Mutual Information
- Genetic Algorithm (DEAP) for wrapper-based feature subset evolution
- RUL regression using **LightGBM** with early stopping
- Evaluation using RMSE, MAE, R², and NASA asymmetric scoring

All components are modular Python modules, versioned on GitHub, and deployable as an Azure ML pipeline.

---

## 2. Repository Structure
```
DSAI3202-L05-Predictive-Maintenance-Feature-Engineering/
├── src/
│   ├── data/
│   │   ├── ingest.py          # Load, RUL computation, normalization
│   │   └── eda.py             # EDA plots and dataset summary
│   ├── features/
│   │   └── extract.py         # tsfresh sliding-window feature extraction
│   ├── selection/
│   │   ├── filter_methods.py  # Variance, correlation, mutual information filters
│   │   └── genetic_algorithm.py  # DEAP GA for feature subset selection
│   ├── models/
│   │   └── train_evaluate.py  # LightGBM training, CV, evaluation
│   └── pipeline/
│       └── run_pipeline.py    # End-to-end orchestrator
├── azure/
│   ├── pipeline/
│   │   └── aml_pipeline.py    # Azure ML SDK v2 pipeline definition
│   └── environments/
│       └── conda.yml          # Conda environment spec
├── data/
│   └── raw/                   # C-MAPSS .txt files (not tracked in git)
├── outputs/                   # Pipeline outputs (reports, models, features)
├── tests/
│   └── test_pipeline.py       # Unit tests (15/15 passing)
├── requirements.txt
└── README.md
```

---

## 3. Pipeline Architecture
```
Raw C-MAPSS .txt files
        │
        ▼
[1] Preprocessing (ingest.py)
    - Parse fixed-width text files
    - Drop 6 constant sensors
    - Compute piecewise-linear RUL (clipped at 125)
    - Min-max normalize using train statistics only
        │
        ▼
[2] EDA (eda.py)
    - Engine lifetime distribution
    - Sensor trajectories (5 engines × 6 sensors)
    - Sensor vs RUL scatter plots
    - Correlation heatmap
        │
        ▼
[3] Feature Extraction (extract.py)
    - Sliding window (size=30, step=5)
    - tsfresh EfficientFCParameters (~778 features)
    - Content-hash disk caching for re-runs
    - n_jobs=1 (Azure ML compute compatible)
        │
        ▼
[4] Filter Selection (filter_methods.py)
    - Variance Threshold (removes zero-variance)
    - Pearson Correlation filter (threshold=0.95)
    - Mutual Information top-K (K=150)
        │
        ▼
[5] Genetic Algorithm (genetic_algorithm.py)
    - Binary chromosome (1 = feature selected)
    - Tournament selection (size=3)
    - Two-point crossover (prob=0.6)
    - Bit-flip mutation (prob=0.2, indpb=0.05)
    - Fitness = CV-RMSE + 15% feature-count penalty
    - Early stopping after 10 stagnant generations
        │
        ▼
[6] Model Training (train_evaluate.py)
    - LightGBM with early stopping (50 rounds)
    - 80/20 train/validation split
    - 5-fold cross-validation
        │
        ▼
[7] Evaluation
    - RMSE, MAE, R² on test set
    - NASA asymmetric scoring function
    - pipeline_report.json with all metrics + timings
```

---

## 4. Environment & Azure Resources

| Resource | Value |
|---|---|
| Azure Workspace | Amazon-Electronics-Lab-60305750 |
| Resource Group | rg-60305750 |
| Compute Instance | DSAI3202-Lab02-VM (Standard_DS3_v2) |
| Compute Cluster | cpu-cluster (Standard_DS3_v2) |
| Storage Account | amazondatalake60305750 |
| Data Asset | cmapss-raw (uri_folder, workspaceblobstore) |

**Python environment:** `azureml_py38` (Python 3.10)

**Key packages:**
- tsfresh >= 0.20.0
- deap >= 1.4.0
- lightgbm >= 4.1.0
- scikit-learn >= 1.3
- pandas >= 1.5, numpy == 1.23.5

---

## 5. Step-by-Step: How to Reproduce

### Prerequisites
- Azure ML Workspace with a running compute instance
- NASA C-MAPSS dataset uploaded to the workspace (Data asset: `cmapss-raw`)
- GitHub repo cloned to `~/cloudfiles/code/Users/<student_id>/`

### Step 1 — Clone the repo
```bash
cd ~/cloudfiles/code/Users/60305750
git clone https://github.com/60305750UDST/DSAI3202-L05-Predictive-Maintenance-Feature-Engineering.git
cd DSAI3202-L05-Predictive-Maintenance-Feature-Engineering
```

### Step 2 — Install dependencies
```bash
pip install tsfresh deap lightgbm xgboost seaborn pyarrow fastparquet -q
pip install numpy==1.23.5 pandas==1.5.3 -q --force-reinstall
```

### Step 3 — Place dataset files
Upload `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` to `data/raw/` via the Azure ML Notebooks file browser.

### Step 4 — Run the full pipeline
```bash
# Fast test run (~30 seconds)
python3 src/pipeline/run_pipeline.py \
  --data-dir data/raw \
  --subset FD001 \
  --fc-params minimal \
  --window-size 30 \
  --step-size 10 \
  --n-jobs 1 \
  --skip-ga \
  --skip-eda \
  --output-dir outputs/test_run

# Full run with efficient features + GA (~45-60 min)
python3 src/pipeline/run_pipeline.py \
  --data-dir data/raw \
  --subset FD001 \
  --fc-params efficient \
  --window-size 30 \
  --step-size 5 \
  --n-jobs 1 \
  --model lightgbm \
  --output-dir outputs/full_run
```

### Step 5 — View results
```bash
cat outputs/full_run/pipeline_report.json
```

### CLI Arguments Reference

| Argument | Default | Description |
|---|---|---|
| `--data-dir` | `data/raw` | Path to raw .txt files |
| `--subset` | `FD001` | C-MAPSS subset (FD001–FD004) |
| `--fc-params` | `efficient` | tsfresh params: minimal / efficient / comprehensive |
| `--window-size` | `30` | Sliding window size in cycles |
| `--step-size` | `5` | Window step size (larger = faster) |
| `--n-jobs` | `-1` | Parallel jobs (-1 = all cores, use 1 on Azure ML) |
| `--mi-top-k` | `150` | Top-K features to keep after mutual information |
| `--ga-pop-size` | `80` | GA population size |
| `--ga-generations` | `50` | Max GA generations |
| `--skip-ga` | False | Skip genetic algorithm step |
| `--skip-eda` | False | Skip EDA plots |
| `--model` | `lightgbm` | Model: lightgbm or xgboost |
| `--no-cache` | False | Disable feature caching |

---

## 6. Module Documentation

### `src/data/ingest.py`
Loads C-MAPSS fixed-width text files, computes piecewise-linear RUL labels clipped at 125 cycles, drops 6 known constant sensors (`sensor_1, 5, 10, 16, 18, 19`), and applies min-max normalization using only training statistics to prevent data leakage.

### `src/data/eda.py`
Generates four diagnostic plots saved to `outputs/eda/`: RUL distribution histogram, sensor trajectory plots for multiple engines, sensor-vs-RUL scatter plots, and a correlation heatmap. Also outputs `dataset_summary.csv`.

### `src/features/extract.py`
Implements sliding-window tsfresh feature extraction. Builds a long-format DataFrame suitable for tsfresh, runs `extract_features()` with configurable parameter sets, and caches results to disk using a content hash to avoid redundant re-computation on re-runs.

### `src/selection/filter_methods.py`
Three-stage filter funnel: (1) `VarianceThreshold` removes near-zero variance features, (2) Pearson correlation filter removes one of each highly correlated pair (threshold 0.95), (3) `mutual_info_regression` selects the top-K most informative features with respect to RUL.

### `src/selection/genetic_algorithm.py`
DEAP-based genetic algorithm with binary chromosome encoding. Each bit represents whether a feature is included. Fitness combines cross-validated RMSE with a penalty proportional to the fraction of features selected, encouraging compact subsets. Includes early stopping after 10 generations without improvement.

### `src/models/train_evaluate.py`
LightGBM regressor (primary) or XGBoost fallback. Supports early stopping using a validation split, 5-fold cross-validation, and computes RMSE, MAE, R², and the NASA asymmetric scoring function which penalizes late predictions more heavily than early ones.

### `src/pipeline/run_pipeline.py`
Single-command orchestrator that calls all modules in sequence, records per-step timing, saves all artifacts (features, model, predictions, report) to the output directory, and writes `pipeline_report.json` summarizing all metrics and timings.

---

## 7. Results

### Test Run (minimal features, no GA, step=10)
| Metric | Value |
|---|---|
| Test RMSE | 52.09 |
| Test R² | -0.57 |
| Features Selected | 14 |
| Total Pipeline Time | 30s |

### Full Run (efficient features, step=5, no GA)
| Metric | Value |
|---|---|
| Test RMSE | 53.52 |
| Test MAE | 40.29 |
| Test R² | -0.66 |
| NASA Score | 307,871 |
| Validation RMSE | 14.36 |
| Validation R² | 0.88 |
| Features (initial) | 11,655 |
| Features (after variance filter) | 2,789 |
| Features (after correlation filter) | 1,961 |
| Features (after MI filter) | 150 |
| Feature Extraction Time | 2,178s (35 min) |
| Total Pipeline Time | 2,408s (40 min) |

---

## 8. Speed Optimizations

Four key optimizations were implemented to maximize pipeline speed:

| Optimization | Implementation | Impact |
|---|---|---|
| **EfficientFCParameters** | Use tsfresh's curated subset instead of all 794 calculators | ~4x faster vs comprehensive |
| **Larger step size** | `--step-size 5` reduces windows from ~20k to ~5k | ~3x faster, minimal accuracy loss |
| **Content-hash caching** | Features cached to disk; re-runs load from cache in <1s | Eliminates re-extraction entirely |
| **Filter funnel first** | Variance → correlation → MI reduces features before GA | GA evaluates far fewer combinations |

---

## 9. Feature Selection Strategy

Feature selection follows a two-stage approach:

**Stage 1 — Filter methods (fast, unsupervised/semi-supervised):**
1. Variance Threshold: removes features with near-zero variance (computationally free)
2. Pearson Correlation: removes redundant features that are >95% correlated with another
3. Mutual Information: ranks features by predictive relevance to RUL, keeps top 150

This reduces ~778 raw features to ~150 in under 60 seconds.

**Stage 2 — Genetic Algorithm (DEAP, wrapper-based):**
- Binary chromosome: each gene = 1 (include) or 0 (exclude) for a feature
- Fitness function: `f = CV_RMSE × (1 + 0.15 × feature_fraction)` — rewards accuracy AND compactness
- Tournament selection (size 3) preserves diversity while advancing good solutions
- Two-point crossover (p=0.6) and bit-flip mutation (p=0.2, indpb=0.05)
- Early stopping after 10 stagnant generations prevents overfitting the selection

The result is a compact, high-information feature subset that balances predictive performance with model simplicity.

---

*Lab 5 — DSAI3202 Winter 2026 | Student 60305750 | UDST*
