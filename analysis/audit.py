import pandas as pd,numpy as np,sys
from pathlib import Path
base=Path(sys.argv[1])/'data/predictions'
for seed in sys.argv[2:]:
    folder=base if seed=='42' else base/f'seed_{seed}'
    a=pd.read_csv(folder/'group_calibration.csv')
    p=pd.read_parquet(folder/'test_interval_predictions.parquet')
    assert len(p)==2094765
    rows=[]
    for method in ['raw','split','cqr','group']:
        lo,hi=[p[f'{method}_{b}_90'] for b in ('lower','upper')]
        for pct in [80,90]:
            l,h=[p[f'{method}_{b}_{pct}'] for b in ('lower','upper')]
            med=p.y_pred if method=='split' else p.cqr_median
            assert (l<=h).all() and np.isfinite([l,h]).all()
            rows.append(dict(seed=seed,method=method,level=pct,events=len(p),inverted=int((l>h).sum()),
                median_outside=int(((med<l)|(med>h)).sum()),
                outside90=int(((lo>l)|(hi<h)).sum()) if pct==80 else None))
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(f'audit_{seed}.csv',index=False)
