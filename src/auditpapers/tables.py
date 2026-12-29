"""Table storage. Parquet is the format of record.

Where pyarrow is unavailable, a CSV fallback can be enabled explicitly with
AUDITPAPERS_ALLOW_CSV=1. The format actually used is recorded in the artifact
row, so the lineage never claims Parquet for a CSV file.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .predictions import CSV_TYPES


def parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def write_table(frame: pd.DataFrame, stem: str | Path) -> tuple[Path, str]:
    """Write ``frame`` next to ``stem``. Returns (path, format)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    if parquet_available():
        path = stem.with_suffix(".parquet")
        frame.to_parquet(path, index=False, engine="pyarrow", compression="zstd")
        return path, "parquet"
    if os.environ.get("AUDITPAPERS_ALLOW_CSV") == "1":
        path = stem.with_suffix(".csv")
        frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
        return path, "csv"
    raise RuntimeError(
        "pyarrow is required to write Parquet. Install it, or set AUDITPAPERS_ALLOW_CSV=1 "
        "to accept the CSV fallback (the fallback is recorded in the artifact row)."
    )


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a table written by ``write_table``: every table stored today is a prediction table.

    Parquet keeps the types of its columns; a CSV file is read with the types of the
    prediction table (``predictions.CSV_TYPES``).
    """
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path, engine="pyarrow")
    if path.suffix == ".csv":
        # keep_default_na=False: a channel named "NA" stays text. round_trip: the default parser
        # is off by one ulp on some values, which would make a recomputed metric differ from the
        # stored one.
        return pd.read_csv(path, dtype=CSV_TYPES, keep_default_na=False, float_precision="round_trip")
    raise ValueError(f"unsupported table format: {path.suffix}")
