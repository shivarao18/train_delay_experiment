import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
from prepare_data import outcome_time

for part in ["train","calibration","test"]:
    current = root / f"data/prepared/{part}.parquet"
    old = root / f"data/before_purge/prepared/{part}.parquet"
    keys = ["snapshot_ts","planned_horizon_sec","last_known_delay_sec","y_delta_sec"]
    if part == "test":
        df = pd.read_parquet(current, columns=keys + ["obs_horizon_min"])
        np.testing.assert_array_equal((outcome_time(df)-df.snapshot_ts).dt.total_seconds(),
                                      (df.obs_horizon_min * 60).round())
        keep = np.ones(len(df),dtype=bool)
    else:
        boundary = pd.Timestamp("2024-10-17 07:53:56" if part == "train" else "2025-01-01")
        df = pd.read_parquet(old,columns=keys)
        keep = (outcome_time(df)<boundary).to_numpy()
        assert (outcome_time(pd.read_parquet(current,columns=keys))<boundary).all()
    columns = pq.ParquetFile(old).schema.names
    assert columns == pq.ParquetFile(current).schema.names
    for j in range(0,len(columns),15):
        cols = columns[j:j+15]
        a = pd.read_parquet(old,columns=cols).loc[keep].reset_index(drop=True)
        b = pd.read_parquet(current,columns=cols)
        pd.testing.assert_frame_equal(a,b,check_exact=True)
    print(part,"exact retained rows",keep.sum(),"removed",(~keep).sum(),"columns",len(columns),flush=True)
