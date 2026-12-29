# When 90% coverage hides missed train delays

This civil engineering education project uses Belgian passenger trains to study when a forecast is reliable enough to inform a decision. XGBoost predicts how much delay will change over the next 15 scheduled events. The experiment compares point errors and prediction intervals across operating conditions.

## Corrected WSL results

**For trains already more than five minutes late, delay-group calibration raised coverage from 86.13% to 88.92% compared with pooled CQR.** The intervals widened by 65.2 seconds on average. Both methods covered 90.10% of events overall.

| Method at 90% nominal coverage | All events | Delay >5 min | Mean width for delay >5 min |
|---|---:|---:|---:|
| Split conformal | 90.68% | 71.08% | 363.8 s |
| Raw quantiles | 90.36% | 86.54% | 661.4 s |
| Pooled conformalized quantile regression (CQR) | 90.10% | 86.13% | 639.6 s |
| Delay-group CQR | 90.10% | 88.92% | 704.8 s |

These are means across three WSL fits (seeds 42, 43 and 44) on the same 2,094,765 test events in 2025. The heavy-delay subgroup contained 203,821 events. Mean absolute error was 87.78 seconds for XGBoost and 98.04 seconds for persistence, which predicts no change in delay.

The corrected split excludes 133 training outcomes observed at or after calibration began. All 1,243,140 remaining training events, 314,522 calibration events and 2,094,765 test events matched the corresponding original rows. The main conclusion held after the correction. Group calibration helped late trains but still fell short of the 90% target.

[Research findings and paired confidence intervals](research_findings.md) · [Seed sensitivity](reports/seed_sensitivity.csv) · [Cutoff audit](reports/boundary_audit.csv)

## Reproduce the experiment

Use a WSL Ubuntu terminal in the repository root. The reference run used Python 3.14. The [RIDE Gold Lite dataset](https://huggingface.co/datasets/orailix/ride-gold-lite) provides training snapshots from 2023–2024 and test snapshots from 2025. The download step retrieves approximately 7.3 GB. Omit that step if the raw files are already present.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v
python src/download_data.py
python src/prepare_data.py
python src/run_validation.py
RIDE_MODEL_SEED=42 python src/validate_intervals.py --block week
```

Preparation reconstructs observation times to the second and records exclusions in `data/prepared/boundary_audit.csv`. Rebuild any splits made before this correction. The runner fits Modules 1 and 2 and performs daily validation for each seed. Seed 42 uses the default output directories. Seeds 43 and 44 use subdirectories. The last command repeats validation with calendar-week blocks for seed 42.

**Comparing an existing pre-correction run.** If the original prepared data, models, predictions and reports are still in their default locations, run `bash rerun_purged.sh` **instead of** the preparation and training commands above. It backs them up in `data/before_purge/`, stops if that backup already exists, and writes progress to `reports/purged.log`. A fresh clone can reproduce the corrected fits. Recreating historical paired differences requires the original predictions.

## Reading the results

- [Daily validation](reports/validation_day.csv) and [weekly validation](reports/validation_week.csv) report event-weighted estimates and paired differences from pooled CQR. Coverage and miss rates are proportions. Smaller interval scores indicate a better balance between width and missed outcomes.
- [Paired cutoff comparisons](reports/purge_comparison/) measure corrected minus original performance on identical events. These comparisons answer a different question from comparing methods within a run.
- [Module 3](src/module3_drift.py) examines observed horizons and monthly variation. [Module 4](src/module4_scenarios.py) selects illustrative decision cases. [Module 5](module5_findings.md) explores SHAP attributions and requires the optional `shap` package. The existing notebook, scenarios and SHAP analysis predate the cutoff correction. Use the linked validation tables for current paper results.

The railway experiment measures forecast performance. The [ASEE proposal](asee_proposal.md) describes the planned assessment of student learning.

Data sources include [RIDE](https://arxiv.org/abs/2606.05070), Infrabel Open Data and Open-Meteo. See the dataset card for attribution and reuse terms.
