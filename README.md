# Train-Delay Forecasting: Trustworthy AI Decision-Making

## Project Overview
This repository contains the technical foundation for a project-based learning module designed for undergraduate civil-engineering students. The objective is to move beyond teaching basic model training and focus on evaluating whether an AI prediction is sufficiently reliable for real-world infrastructure decisions.

The pipeline is built on the public [RIDE Gold Lite](https://huggingface.co/datasets/orailix/ride-gold-lite) dataset (Elliker et al., 2026): Belgian passenger railway operations with a fixed forward-in-time benchmark design - training snapshots from 2023-2024, test snapshots from 2025 - so temporal drift is inherent to the task.

## Directory Architecture
*   `data/raw/`: RIDE Gold Lite download (core evaluation table + tabular arrays, ~7.3 GB).
*   `data/prepared/`: Partially prepared student datasets (interpretable features in physical units, chronological train / calibration / test splits) plus a `column_manifest.csv` documenting every column.
*   `data/models/`, `data/predictions/`: Fitted models and test-set predictions with intervals.
*   `notebooks/`: `reliability_analysis.ipynb` - visual walkthrough of reliability diagrams, drift, and decision scenarios.
*   `src/`: Core Python scripts (see pipeline below).
*   `reports/`: Figures and the mined decision-scenario table.
*   `requirements.txt`: Pinned project dependencies.

## Running the Pipeline
Inside the project virtual environment:

```bash
python src/download_data.py        # fetch RIDE Gold Lite (core + tabular)
python src/prepare_data.py         # build train / calibration / test parquets
python src/module1_accuracy.py     # Module 1: XGBoost vs naive baseline, MAE breakdowns
python src/module2_uncertainty.py  # Module 2: MAPIE split conformal + CQR intervals
python src/module3_drift.py        # Module 3: conditional coverage, temporal drift
python src/module4_scenarios.py    # Module 4: mined engineering decision scenarios
```

Every script prints its metrics (MAE, coverage, interval width) to the console and saves its artifacts under `data/` and `reports/`.

## Technical Modules
*   **Module 1: Prediction Accuracy.** Scaffolded XGBoost workflow predicting the change in a train's delay at its next 15 scheduled events. Evaluated by MAE against a translation baseline ("delay stays the same"), overall and by horizon / delay-change bins.
*   **Module 2: Prediction Uncertainty.** Two contrasting conformal methods via MAPIE: split conformal prediction (near-constant width, marginal coverage guarantee) and conformalized quantile regression (adaptive width). Coverage, width, and a reliability diagram (nominal vs empirical coverage).
*   **Module 3: Temporal Drift & Conditional Reliability.** Chronological evaluation (calibrate on late-2024 data, test on 2025) sliced by prediction horizon, delay regime, congestion, and test month.
*   **Module 4: Engineering Decision-Making.** Real test instances where predictions are accurate but uncertain, narrow but miscalibrated, or degrade with horizon and disruption - the raw material for decision-making exercises.

## Group calibration and statistical validation

The updated Module 2 fixes duplicate quantile fitting and saves the fitted
models for both levels. Rebuild the prepared splits once, even if you already
downloaded RIDE. Service date is metadata only. The preparation step checks
RIDE's adjusted current delay against the evaluation table.

From the repository root in the activated WSL virtual environment, run:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python src/prepare_data.py
python src/module1_accuracy.py
python src/module2_uncertainty.py
python src/validate_intervals.py
python src/validate_intervals.py --block week
```

For seed sensitivity, replace the Module 1, Module 2 and daily validation
commands with `python src/run_validation.py`. It reruns those three steps for
model seeds 42, 43 and 44 on the same prepared rows. Seed 42 refreshes the
default outputs. Other seeds use seed-specific subdirectories. Compare
`reports/seed_sensitivity.csv` descriptively. These fits share a test set.

### Interpretation

- Compare split conformal, raw quantiles, pooled MAPIE CQR and delay-group
  CQR at 90% (primary) and 80%. Group CQR uses the same fitted quantiles,
  adding a separate correction for current delay ≤60 s, (60,300] s or >300 s.
  For n calibration events in a band, use the ceil((n+1) × nominal coverage)
  ordered score max(lower − y, y − upper). Below 200 events use pooled CQR.
  See `data/predictions/group_calibration.csv` for counts and corrections.
  Raw crossed quantiles are reordered for raw scoring and counted in the audit.
  Invalid calibrated intervals stop the run.
- `reports/validation_day.csv` and `validation_week.csv` contain event-weighted
  estimates and paired differences (method minus pooled CQR) with percentile
  intervals from 2,000 resamples of whole service days or Monday–Sunday weeks
  within each slice. Single-block intervals are unavailable. The three point
  metrics are shared across methods and listed once under CQR. Their MAE
  difference is XGBoost minus persistence.
- Coverage, shortfall and lower/upper miss rates are proportions. Interval
  score in seconds equals width plus 2 / (1 − nominal coverage) times distance
  outside the interval. Lower scores are better. Planned horizons below zero
  are overdue. High congestion exceeds the calibration 75th percentile of
  nearby train counts. The joint slice combines this with delay >300 s and
  differs from Module 4's link-delay definition.
- Results describe held-out performance conditional on fitted models.
  Overlapping forecasts and temporal change may violate exchangeability.
  Group calibration does not ensure future subgroup coverage under drift.
  Treat new comparisons on the previously explored 2025 period as exploratory.
