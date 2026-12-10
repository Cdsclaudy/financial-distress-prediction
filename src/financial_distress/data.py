"""Dataset loading and feature preparation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


TARGET_COLUMN = "Financial Distress"
DISTRESS_THRESHOLD = -0.50
REQUIRED_COLUMNS = {"Company", "Time", TARGET_COLUMN}
EXCLUDED_FEATURES = {"Company", "Time", TARGET_COLUMN, "x80"}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load the project CSV (or single-file ZIP) and validate its core columns."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")

    frame = pd.read_csv(source)
    missing_columns = REQUIRED_COLUMNS.difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Dataset contains no records.")

    frame[TARGET_COLUMN] = pd.to_numeric(frame[TARGET_COLUMN], errors="raise")
    return frame


def prepare_features(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return numeric predictors, thresholded distress labels, and company groups."""
    missing_columns = REQUIRED_COLUMNS.difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    features = frame.drop(columns=[c for c in EXCLUDED_FEATURES if c in frame.columns])
    non_numeric = features.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise ValueError(
            "Model features must be numeric after excluding x80; "
            f"non-numeric columns: {', '.join(non_numeric)}"
        )

    distress = (
        pd.to_numeric(frame[TARGET_COLUMN], errors="raise")
        .le(DISTRESS_THRESHOLD)
        .astype("int8")
        .rename("distress")
    )
    companies = frame["Company"].rename("Company")
    return features, distress, companies
