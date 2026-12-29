"""Delay-stratified CQR using calibration rows only."""

import math

import numpy as np


def delay_band(delay):
    values = np.asarray(delay)
    if not np.isfinite(values).all():
        raise ValueError("Missing or invalid delay")
    return np.select([values <= 60, values <= 300], [0, 1], default=2)


BANDS = ("<=60s", "(60,300]s", ">300s")


def grouped_cqr(cal_delay, y_cal, cal_lo, cal_hi, test_delay, test_lo, test_hi,
                pooled_lo, pooled_hi, pct, min_rows=200):
    """Return bounds plus an audit table. Sparse groups use MAPIE pooled bounds."""
    cal = delay_band(cal_delay)
    test = delay_band(test_delay)
    scores = np.maximum(np.asarray(cal_lo) - np.asarray(y_cal),
                        np.asarray(y_cal) - np.asarray(cal_hi))
    if not np.isfinite(scores).all():
        raise ValueError("Invalid calibration scores")
    lo = np.array(pooled_lo, dtype=float, copy=True)
    hi = np.array(pooled_hi, dtype=float, copy=True)
    audit = []
    for i, label in enumerate(BANDS):
        sample = scores[cal == i]
        n = len(sample)
        k = math.ceil((n + 1) * pct / 100)
        fallback = n < min_rows or k > n
        q = np.nan
        mask = test == i
        if not fallback:
            q = np.partition(sample, k - 1)[k - 1]
            lo[mask] = np.asarray(test_lo)[mask] - q
            hi[mask] = np.asarray(test_hi)[mask] + q
        audit.append(dict(pct=pct, band=label, calibration_rows=n, rank=k,
                          test_rows=int(mask.sum()), pooled_fallback=fallback,
                          correction_sec=q))
    if np.any(lo > hi):
        raise ValueError("Inverted group intervals. Inspect quantile crossings.")
    return lo, hi, audit
