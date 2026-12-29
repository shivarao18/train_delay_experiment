"""Pair old and purged predictions. Run with repository root and seed."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
root = Path(sys.argv[1])
sys.path.insert(0, str(root / 'src'))
from validate_intervals import metrics

seed = int(sys.argv[2])
folder = '' if seed == 42 else f'seed_{seed}'
suffix = Path('predictions') / folder / 'test_interval_predictions.parquet'
baseline = Path(sys.argv[3]) if len(sys.argv) > 3 else root / 'data/before_purge'
old = pd.read_parquet(baseline / suffix)
new = pd.read_parquet(root / 'data' / suffix)
keys = ['service_date', 'snapshot_ts', 'train_id', 'horizon_step']
assert not old.duplicated(keys).any()
for col in keys + ['last_known_delay_sec','planned_horizon_sec','y_delta_sec','high_congestion']:
    np.testing.assert_array_equal(old[col].to_numpy(), new[col].to_numpy())
days = pd.to_datetime(old.service_date, format='%d%b%Y')
heavy = old.last_known_delay_sec > 300
rows = []
for group, subset in [('all', np.ones(len(old), bool)), ('>300s', heavy),
                      ('heavy_high', heavy & old.high_congestion)]:
    dates = days[subset]
    draws = []
    for unit, key in [('day', dates), ('week', dates.dt.to_period('W-SUN'))]:
        ids, labels = pd.factorize(key)
        n = len(labels)
        counts = np.random.default_rng(2025).multinomial(n, np.full(n, 1/n), size=2000)
        draws.append((unit, ids, counts, counts @ np.bincount(ids)))

    def record(method, level, metric, a, b):
        diff = b.astype(float) - a.astype(float)
        for block, ids, counts, total in draws:
            estimates = (counts @ np.bincount(ids, weights=diff)) / total
            lo, hi = np.quantile(estimates,[.025,.975])
            rows.append(dict(seed=seed,group=group,method=method,pct=level,metric=metric,
                             block=block,events=len(diff),previous=a.mean(),purged=b.mean(),
                             change=diff.mean(),low95=lo,high95=hi))

    y = old.loc[subset,'y_delta_sec'].to_numpy(float)
    record('point',0,'mae_sec',*(abs(y - df.loc[subset,'y_pred'].to_numpy(float))
                                for df in [old,new]))
    for level in ((90,) if len(sys.argv) > 3 else (90,80)):
        for method in ('split','raw','cqr','group'):
            a,b = [metrics(y,df.loc[subset,f'{method}_lower_{level}'].to_numpy(float),
                           df.loc[subset,f'{method}_upper_{level}'].to_numpy(float),level)
                   for df in (old,new)]
            for name in a:
                record(method,level,name,a[name],b[name])
out = pd.DataFrame(rows)
prefix = 'control' if len(sys.argv) > 3 else 'paired'
out.to_csv(f'{prefix}_{seed}.csv',index=False)
print(out.query("block=='day' and (method=='point' or (pct==90 and method=='group' and metric=='coverage'))").to_string(index=False))
