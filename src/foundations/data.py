"""Read a dataset, and stop early if it isn't the one an analysis expects."""

from pathlib import Path

import pandas as pd


def read(path: Path, columns: set[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} has no column {', '.join(sorted(missing))}.")
    if frame.empty:
        raise ValueError(f"{path.name} has no rows.")
    return frame
