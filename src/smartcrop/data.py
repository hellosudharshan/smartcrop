"""Loading and validating the crop recommendation dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from smartcrop.config import DATA_PATH, FEATURE_COLUMNS, TARGET


def load_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and check it has every feature column and the label."""
    df = pd.read_csv(path)
    missing = [c for c in [*FEATURE_COLUMNS, TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if df[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Dataset has missing feature values")
    return df


def split_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y). Features stay numeric; only the label is a category."""
    return df[FEATURE_COLUMNS].astype(float), df[TARGET].astype(str)
