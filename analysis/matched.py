"""Run from an activated project environment with the project root as argument."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import Booster

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
from common import feature_columns
from conformal_groups import delay_band, grouped_cqr
from validate_intervals import metrics

cal = pd.read_parquet(root / "data/prepared/calibration.parquet")
X = cal[feature_columns(cal)]
y = cal.y_delta_sec.to_numpy(dtype=float)
results = []
for seed in map(int, sys.argv[2:] or [42, 43, 44]):
    folder = "" if seed == 42 else f"seed_{seed}"
    models = root / "data/models" / folder
    outputs = root / "data/predictions" / folder
    pct = 90
    def predict(side):
        model = Booster()
        model.load_model(bytearray((models / f"xgb_cqr_{side}_{pct}.json").read_bytes()))
        model.set_param({"nthread": 3})
        return model.inplace_predict(X)
    low, high = predict("lo"), predict("hi")
    scores = np.maximum(low - y, y - high)
    k = int(np.ceil((len(y) + 1) * pct / 100))
    correction = np.partition(scores, k - 1)[k - 1]
    df = pd.read_parquet(outputs / "test_interval_predictions.parquet", columns=[
        "service_date", "last_known_delay_sec", "y_delta_sec", "high_congestion",
        "group_lower_90", "group_upper_90", "raw_lower_90", "raw_upper_90"])
    audit = pd.read_csv(outputs / "group_calibration.csv")
    audit = audit[audit.pct == pct]
    assert len(audit) == 3 and not audit.pooled_fallback.any()
    band = delay_band(df.last_known_delay_sec)
    delta = audit.correction_sec.to_numpy()[band]
    lo = df.group_lower_90.to_numpy() + delta
    hi = df.group_upper_90.to_numpy() - delta
    np.testing.assert_allclose(np.minimum(lo, hi), df.raw_lower_90, atol=1e-4)
    np.testing.assert_allclose(np.maximum(lo, hi), df.raw_upper_90, atol=1e-4)
    a, b, _ = grouped_cqr(cal.last_known_delay_sec, y, low, high,
        df.last_known_delay_sec, lo, hi, lo, hi, pct)
    np.testing.assert_allclose(a, df.group_lower_90, atol=1e-4)
    np.testing.assert_allclose(b, df.group_upper_90, atol=1e-4)
    truth = df.y_delta_sec.to_numpy(dtype=float)
    pooled = metrics(truth, lo - correction, hi + correction, pct)
    grouped = metrics(truth, a, b, pct)
    dates = pd.to_datetime(df.service_date, format="%d%b%Y")
    for label, mask in [("all", band >= 0), ("<=60s", band == 0),
                        ("(60,300]s", band == 1), (">300s", band == 2),
                        ("heavy_high", (band == 2) & df.high_congestion.to_numpy())]:
        for block in ("day", "week"):
            days = dates[mask]
            ids, keys = pd.factorize(days if block == "day" else days.dt.to_period("W-SUN"))
            n = len(keys)
            w = np.random.default_rng(2025).multinomial(n, np.full(n, 1/n), size=2000)
            size = w @ np.bincount(ids)
            for name in pooled:
                p = pooled[name][mask].astype(float)
                g = grouped[name][mask].astype(float)
                draws = (w @ np.bincount(ids, weights=g-p)) / size
                lower, upper = np.quantile(draws, [.025, .975])
                results.append(dict(seed=seed, subgroup=label, metric=name,
                    events=len(p), block=block, blocks=n, pooled_correction_sec=correction,
                    pooled_symmetric=p.mean(), grouped=g.mean(), group_minus_pooled=(g-p).mean(),
                    low95=lower, high95=upper))
    pd.DataFrame(results).to_csv(f"matched_{seed}.csv", index=False)
    results.clear()
    print("Verified seed", seed, flush=True)
