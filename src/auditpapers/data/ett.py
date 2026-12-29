"""ETT (Electricity Transformer Temperature) hourly datasets.

This file and `windows.py` are copied alone into a remote job as `apdata/` (training.py), so
they import nothing of this package but each other.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ETT_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


def load_ett(path: str | Path) -> tuple[pd.DatetimeIndex, np.ndarray]:
    # round_trip: parse every number to the nearest double, whatever the pandas version or engine.
    frame = pd.read_csv(path, float_precision="round_trip")
    missing = [c for c in ["date", *ETT_COLUMNS] if c not in frame.columns]
    if missing:
        raise ValueError(f"not an ETT file, missing columns: {missing}")
    # C order: pandas hands back column-major memory, and NumPy sums in memory order, so the
    # layout would otherwise change the scaling statistics in the last bits.
    values = np.ascontiguousarray(frame[ETT_COLUMNS].to_numpy(dtype=np.float64))
    if not np.isfinite(values).all():
        raise ValueError("ETT file contains NaN or infinity")
    dates = pd.DatetimeIndex(pd.to_datetime(frame["date"]))
    if dates.hasnans or not np.all(np.diff(dates.to_numpy(dtype="datetime64[ns]")) == np.timedelta64(1, "h")):
        raise ValueError("ETT rows must have consecutive hourly timestamps")
    return dates, values
