"""Paired service-day or calendar-week bootstrap for fixed forecasts."""

import argparse

import numpy as np
import pandas as pd

from conformal_groups import BANDS, delay_band

METHODS = ("cqr", "group", "split", "raw")


def metrics(y, lower, upper, pct):
    if np.any(lower > upper) or not np.isfinite([y, lower, upper]).all():
        raise ValueError("Invalid observations or interval bounds")
    width = upper - lower
    miss = np.maximum(lower - y, 0) + np.maximum(y - upper, 0)
    return dict(coverage=(miss == 0), below=(y < lower), above=(y > upper),
                width_sec=width, score_sec=width + 200 / (100 - pct) * miss)


def summarize(frame, pct, block, repetitions, seed):
    dates = pd.to_datetime(frame.service_date, format="%d%b%Y")
    keys = dates if block == "day" else dates.dt.to_period("W-SUN")
    ids, blocks = pd.factorize(keys)
    if (ids < 0).any():
        raise ValueError("Missing service dates")
    n = len(blocks)
    counts = np.bincount(ids)
    rng = np.random.default_rng(seed)
    # One set of block multiplicities for every forecast and metric.
    weights = rng.multinomial(n, np.full(n, 1 / n), size=repetitions)
    totals = weights @ counts
    y = frame.y_delta_sec.to_numpy(dtype=float)
    pred = frame.y_pred.to_numpy(dtype=float)
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite point predictions")
    base = {}
    for method in METHODS:
        data = metrics(y, frame[f"{method}_lower_{pct}"].to_numpy(dtype=float),
                       frame[f"{method}_upper_{pct}"].to_numpy(dtype=float), pct)
        if method == "cqr":
            data["xgb_mae_sec"] = np.abs(y - pred)
            data["persistence_mae_sec"] = np.abs(y)
            data["mae_difference_sec"] = data["xgb_mae_sec"] - data["persistence_mae_sec"]
        for name, values in data.items():
            sums = np.bincount(ids, weights=values)
            point = sums.sum() / len(y)
            draws = weights @ sums / totals
            if method == "cqr":
                base[name] = point, draws
            ref, paired = base[name]

            def ci(samples):
                if n < 2:
                    return np.nan, np.nan
                return np.quantile(samples, [0.025, 0.975])

            low, high = ci(draws)
            dl, dh = ci(draws - paired)
            yield dict(method=method, pct=pct, metric=name, estimate=point,
                       low95=low, high95=high, difference_vs_cqr=point - ref,
                       diff_low95=dl, diff_high95=dh, events=len(y), days=dates.nunique(),
                       blocks=n, block=block, repetitions=repetitions, bootstrap_seed=seed,
                       shortfall=max(0., pct / 100 - point) if name == "coverage" else np.nan)


def slices(df):
    yield "overall", "all", df
    bands = delay_band(df.last_known_delay_sec)
    for i, label in enumerate(BANDS):
        yield "delay", label, df.loc[bands == i]
    horizon = pd.cut(df.planned_horizon_sec / 60, [-np.inf, 0, 5, 15, 30, 45, np.inf],
                     right=False, labels=["overdue", "0-5", "5-15", "15-30", "30-45", "45+"])
    for label, group in df.groupby(horizon, observed=True):
        yield "planned_minutes", label, group
    for high, group in df.groupby("high_congestion"):
        yield "congestion", "high" if high else "low", group
    yield "joint", "heavy_high", df.loc[(bands == 2) & df.high_congestion]
    for month, group in df.groupby("month"):
        yield "month", month, group


def main():
    from common import PREDICTIONS_DIR, RANDOM_SEED, REPORTS_DIR, ensure_dirs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=2025)
    parser.add_argument("--block", choices=["day", "week"], default="day")
    args = parser.parse_args()
    if args.repetitions < 2:
        parser.error("Use at least two bootstrap draws")
    ensure_dirs()
    df = pd.read_parquet(PREDICTIONS_DIR / "test_interval_predictions.parquet")
    rows = []
    for condition, label, frame in slices(df):
        if frame.empty:
            continue
        for pct in (90, 80):
            for row in summarize(frame, pct, args.block, args.repetitions, args.bootstrap_seed):
                rows.append(dict(condition=condition, group=label, model_seed=RANDOM_SEED, **row))
    table = pd.DataFrame(rows)
    path = REPORTS_DIR / f"validation_{args.block}.csv"
    table.to_csv(path, index=False)
    print(table.loc[(table.condition == "overall") & (table.pct == 90),
                    ["method", "metric", "estimate", "low95", "high95"]].to_string(index=False))
    print(path)


if __name__ == "__main__":
    main()
