# Module 5 findings from the original models

The corrected WSL experiment reran model training and interval validation. It did not recompute TreeSHAP. Use the [corrected research findings](research_findings.md) for the current performance estimates. The attributions below describe the earlier fits.

[Module 5](src/module5_explainability.py) sampled 1,000 disrupted event rows and 1,000 other event rows. Disrupted rows had current delay above 300 seconds and mean link delay above the 90th percentile. The pooled ranking gives each stratum equal weight. It does not estimate network-wide importance.

## Mean absolute SHAP contributions in seconds

Point contributions explain the predicted change in delay. Width contributions subtract the 5th-percentile model’s SHAP values from the 95th-percentile model’s values before taking absolute magnitudes. A constant conformal correction changes the intercept only. The ratio divides disrupted by other-event mean magnitudes. The original table calls the latter group normal.

| Feature | Point \|SHAP\| (s) | Width \|SHAP\| (s) | Normal Width (s) | Disrupted Width (s) | Disruption Amplification |
|## Interpretation

- The most recent delay had the highest mean absolute contribution to the point forecast. The most recent planned offset had the largest contribution to interval width in the balanced sample.
- During disruptions, mean link delay ranked third at 102.6 s, following the previous planned offset (111.3 s) and planned horizon (103.1 s). The 3.58 ratio concerns the attribution magnitude. It does not mean congestion multiplied total interval width by 3.58.
- The two horizon features had mean absolute contributions of 42.5 and 39.7 s among other events. Their sum of 82.2 s measures combined magnitudes, not a signed increase in width. The table cannot establish which feature dominates at every horizon.
- Local explanations illustrate how the fitted quantiles produced particular widths. A single miss cannot establish distribution shift or show which disruptions the calibration set contained.

[Full historical feature table](reports/shap_feature_importance.csv) · [Global figure](reports/figures/shap_point_vs_width.png) · [Local cases](reports/figures/shap_scenario_explanations.png)
