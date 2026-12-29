# Train-delay forecasts after enforcing the outcome cutoff

## Research finding

We excluded 133 of 1,243,273 training events (0.0107%) whose outcomes were observed at or after the calibration boundary. Across three XGBoost seeds, mean absolute error changed from 87.821 to 87.775 seconds. For trains already more than five minutes late, mean coverage of nominal 90% delay-group intervals changed from 88.987% to 88.920%. The correction preserved the substantive finding. Group-specific calibration improved coverage for late trains but did not fully achieve the nominal level.

## Paired comparison of the two Ubuntu runs

Each row uses the same 2,094,765 test events in both runs. The heavy-delay subgroup comprises 203,821 events. Changes are corrected minus previous. Parentheses contain 95% percentile intervals from 2,000 paired service-day bootstrap draws.

| Seed | MAE before → after (s) | MAE change (s) | Heavy-delay group coverage before → after | Coverage change (percentage points) |
|---|---:|---:|---:|---:|
| 42 | 87.812 → 87.747 | −0.065 (−0.138, +0.011) | 89.009% → 88.941% | −0.069 (−0.156, +0.015) |
| 43 | 87.817 → 87.769 | −0.048 (−0.127, +0.031) | 88.989% → 88.913% | −0.076 (−0.144, −0.009) |
| 44 | 87.833 → 87.810 | −0.023 (−0.093, +0.048) | 88.962% → 88.906% | −0.057 (−0.134, +0.018) |

All three MAE intervals include zero. Only seed 43’s heavy-delay coverage interval excludes zero. Report the correction as a data-integrity improvement. The small changes do not establish a predictive benefit or statistical equivalence. The seeds share a test set, so the averages are descriptive.

## Corrected 90% results averaged over seeds

| Method | Overall coverage | Heavy-delay coverage | Heavy-delay width (s) | Heavy-delay interval score (s) |
|---|---:|---:|---:|---:|
| Split conformal | 90.68% | 71.08% | 363.8 | 2,286.2 |
| Raw quantiles | 90.36% | 86.54% | 661.4 | 1,591.8 |
| Pooled MAPIE CQR | 90.10% | 86.13% | 639.6 | 1,599.9 |
| Delay-group CQR | 90.10% | 88.92% | 704.8 | 1,582.2 |

Compared with pooled MAPIE conformalized quantile regression (CQR), group CQR gained 2.79 percentage points of coverage in the heavy-delay subgroup at a cost of 65.2 seconds of mean width. Its mean interval score improved by 17.7 seconds (lower is better). Overall, pooled CQR retained a slightly better mean score (688.2 vs 689.9 seconds).

MAPIE adjusts the tails separately. To isolate grouping, the supplemental analysis used the same symmetric correction rule for both methods. For seed 42, grouping improved heavy-delay coverage from 86.42% to 88.94%, a 2.52 percentage point gain (95% day-block interval 2.42–2.62, week-block interval 2.42–2.63).

## Verification and limitations

- The last retained training outcome was 17 October 2024 at 07:53:24, 32 seconds before calibration. The last calibration outcome was 31 December 2024 at 23:55:15. No calibration outcomes reached 2025.
- All columns of the retained 1,243,140 training rows, 314,522 calibration rows and 2,094,765 test rows matched the previous WSL data exactly after applying the exclusion. Reconstructed test observation times matched the recorded times to the second.
- The WSL run logged five passing tests and completed all three paired comparisons. Separate local checks reconstructed the 90% group bounds for each seed. No saved lower bound exceeded its upper bound. For seed 42, the median fell outside 140 pooled 90% intervals, and 27,311 pooled 80% intervals extended beyond their 90% counterparts. Treat the levels separately.
- These estimates are event-weighted and exploratory. Bootstrap intervals condition on fitted models. The comparison uses only WSL fits. The separate Windows training runs are excluded.

## Reproducibility

The [preparation step](src/prepare_data.py) adds the scheduled offset, current delay and observed delay change to the forecast timestamp, rounding the total offset to the nearest second. It retains only outcomes strictly earlier than the next period. [Boundary audit](reports/boundary_audit.csv) and [split verification](reports/split-check.txt) record the result.

The corrected analysis used calibration bands of ≤60 s, >60 to 300 s and >300 s. For each band, the symmetric CQR correction uses the ordered score max(lower − outcome, outcome − upper) at rank ceil((n + 1) × nominal coverage). All bands had at least 200 observations. None used the pooled fallback.

The interval score equals width plus 2 divided by the nominal miss rate times the distance outside the interval, with zero penalty inside. Lower is better. For heavy-delay events with a nearby train count above the calibration 75th percentile, mean group coverage reached 86.82% across seeds. This subset uses a train-count threshold and differs from the link-delay definition in the [historical SHAP analysis](module5_findings.md).

| Seed | Corrected daily validation | Paired changes | Matched symmetric comparison | Quantile audit |
|---|---|---|---|---|
| 42 | [Daily](reports/validation_day.csv) | [Before and after](reports/purge_comparison/paired_42.csv) | [Matched](reports/checks/matched_42.csv) | [Audit](reports/checks/audit_42.csv) |
| 43 | [Daily](reports/seed_43/validation_day.csv) | [Before and after](reports/purge_comparison/paired_43.csv) | [Matched](reports/checks/matched_43.csv) | [Audit](reports/checks/audit_43.csv) |
| 44 | [Daily](reports/seed_44/validation_day.csv) | [Before and after](reports/purge_comparison/paired_44.csv) | [Matched](reports/checks/matched_44.csv) | [Audit](reports/checks/audit_44.csv) |

The [seed summary](reports/seed_sensitivity.csv) aggregates daily estimates. The [weekly check](reports/validation_week.csv) uses seed 42. Follow the [README](README.md) to fit the models. To regenerate the supplemental checks from the repository root with the virtual environment active, run the following commands. The last check requires the original backup.

```bash
mkdir -p reports/checks
(
  cd reports/checks
  python ../../analysis/matched.py ../..
  python ../../analysis/audit.py ../.. 42 43 44
  python ../../analysis/verify.py ../.. > ../split-check.txt
)
```
