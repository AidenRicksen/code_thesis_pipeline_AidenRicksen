"""
Loads and validates the source dataset.
Returns the raw item matrix (26 columns) and the demographic metadata.
No transformations are applied here — that is handled in preprocessing.py.
"""

import logging
import pandas as pd
from pathlib import Path

from config import (
    DATASET_SOURCE,
    ALL_ITEMS,
    PSS_ITEMS, GAD_ITEMS, PHQ_ITEMS,
    OUTPUTS_LOGS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(OUTPUTS_LOGS / "data_loader.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)


METADATA_COLS = [
    "Age", "Gender", "University", "Department",
    "Academic_Year", "Current_CGPA", "waiver_or_scholarship",
]

SCALE_SCORE_COLS = [
    "Stress Value", "Stress Label",
    "Anxiety Value", "Anxiety Label",
    "Depression Value", "Depression Label",
]


def load_dataset(path: Path = DATASET_SOURCE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the dataset and return (items_df, meta_df).

    Composite scale scores are excluded — the analysis works at item level.
    Rows that are fully identical across items and metadata are removed as
    likely double submissions. Rows with identical item responses but different
    metadata are kept, since two different students can answer identically.
    """
    log.info(f"Loading dataset from: {path}")
    df = pd.read_csv(path)
    log.info(f"Loaded shape: {df.shape}")

    missing_items = [c for c in ALL_ITEMS if c not in df.columns]
    if missing_items:
        raise ValueError(f"Missing item columns in dataset: {missing_items}")

    missing_meta = [c for c in METADATA_COLS if c not in df.columns]
    if missing_meta:
        log.warning(f"Missing metadata columns (non-critical): {missing_meta}")

    present_meta = [c for c in METADATA_COLS if c in df.columns]
    full_dupe_cols = ALL_ITEMS + present_meta
    n_full_dupes = df.duplicated(subset=full_dupe_cols).sum()
    if n_full_dupes > 0:
        df = df.drop_duplicates(subset=full_dupe_cols, keep="first").reset_index(drop=True)
        log.warning(
            f"Removed {n_full_dupes} fully identical rows (same items + same metadata). "
            f"Remaining: {len(df)} rows."
        )
    else:
        log.info("No fully identical rows found.")

    assert len(PSS_ITEMS) == 10
    assert len(GAD_ITEMS) == 7
    assert len(PHQ_ITEMS) == 9

    items_df = df[ALL_ITEMS].copy()
    for col in ALL_ITEMS:
        items_df[col] = pd.to_numeric(items_df[col], errors="raise").astype(int)

    meta_df = df[present_meta].copy()

    _validate_items(items_df)

    log.info(f"Final items_df shape: {items_df.shape}")
    log.info(f"Final meta_df shape:  {meta_df.shape}")

    return items_df, meta_df


def _validate_items(items_df: pd.DataFrame) -> None:
    """Check for duplicates, out-of-range values, and missingness."""
    n_rows = len(items_df)

    # Item-only duplicates are kept — different participants can answer identically
    n_item_dupes = items_df.duplicated().sum()
    if n_item_dupes > 0:
        log.info(f"Identical item-response patterns in {n_item_dupes} rows — retained.")
    else:
        log.info("No duplicate item-response patterns.")

    total_missing = items_df.isna().sum().sum()
    if total_missing > 0:
        per_item = items_df.isna().sum()
        log.warning(f"Missing values: {total_missing} total")
        log.warning(f"Per item:\n{per_item[per_item > 0]}")
    else:
        log.info("No missing values.")

    for col in items_df.columns:
        col_min, col_max = items_df[col].min(), items_df[col].max()
        if col_min < 0 or col_max > 4:
            log.warning(f"{col}: out-of-range values (min={col_min}, max={col_max})")

    log.info(f"Row count: {n_rows} (expected ~2028)")
