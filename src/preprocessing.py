"""
Applies all preprocessing steps to the raw item matrix:
reverse-scoring, missing data handling, and z-score standardisation.
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path

from config import (
    PSS_REVERSE_ITEMS, PSS_ITEM_MAX,
    ALL_ITEMS,
    ITEMS_FILE, ITEMS_SCALED,
    OUTPUTS_LOGS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(OUTPUTS_LOGS / "preprocessing.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)


def reverse_score_pss(items_df: pd.DataFrame) -> pd.DataFrame:
    """
    Reverse-score PSS5-PSS8 so that higher scores consistently mean more distress.
    These four items are positively worded (high raw score = good coping),
    so without reversal they point in the opposite direction from all other items.
    Formula: reversed = PSS_ITEM_MAX - original.
    """
    df = items_df.copy()
    for col in PSS_REVERSE_ITEMS:
        original_mean = df[col].mean()
        df[col] = PSS_ITEM_MAX - df[col]
        log.info(f"Reverse-scored {col}: mean {original_mean:.3f} -> {df[col].mean():.3f}")
    return df


def handle_missing(items_df: pd.DataFrame, strategy: str = "listwise") -> pd.DataFrame:
    """
    Handle missing values with an explicit, logged decision.

    strategy options:
        "listwise" -- drop rows with any missing value (default)
        "mean"     -- impute with per-item mean
        "none"     -- pass through as-is
    """
    n_before = len(items_df)
    n_missing_cells = items_df.isna().sum().sum()

    if n_missing_cells == 0:
        log.info("No missing values — skipping.")
        return items_df.copy()

    log.warning(f"Missing values: {n_missing_cells} cells across {n_before} rows.")

    if strategy == "listwise":
        df = items_df.dropna()
        n_dropped = n_before - len(df)
        log.info(f"Listwise deletion: dropped {n_dropped} rows. Remaining: {len(df)}.")

    elif strategy == "mean":
        df = items_df.copy()
        for col in df.columns:
            n_col_missing = df[col].isna().sum()
            if n_col_missing > 0:
                col_mean = df[col].mean()
                df[col] = df[col].fillna(col_mean)
                log.info(f"Mean imputed {col}: {n_col_missing} cells with mean={col_mean:.3f}")

    elif strategy == "none":
        df = items_df.copy()
        log.info("Missing data strategy: none.")

    else:
        raise ValueError(f"Unknown missing data strategy: '{strategy}'")

    return df


def standardize(items_df: pd.DataFrame) -> pd.DataFrame:
    """
    Z-score standardise all item columns (mean=0, SD=1).
    EFA operates on the correlation matrix so is scale-invariant, but
    the autoencoder is not — standardising prevents items with a wider
    response range from dominating the reconstruction loss.
    """
    df = items_df.copy()
    means = df.mean()
    stds  = df.std(ddof=1)

    zero_var = stds[stds == 0].index.tolist()
    if zero_var:
        log.warning(f"Zero-variance columns (will cause NaN after scaling): {zero_var}")

    df = (df - means) / stds
    log.info("Z-score standardisation applied.")
    return df


def run_preprocessing(
    items_df: pd.DataFrame,
    missing_strategy: str = "listwise",
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the full preprocessing pipeline.
    Returns (items_clean, items_scaled).
    """
    log.info("=== Starting preprocessing ===")

    items_clean  = reverse_score_pss(items_df)
    items_clean  = handle_missing(items_clean, strategy=missing_strategy)
    items_scaled = standardize(items_clean)

    if save:
        items_clean.to_csv(ITEMS_FILE, index=False)
        items_scaled.to_csv(ITEMS_SCALED, index=False)
        log.info(f"Saved cleaned items to: {ITEMS_FILE}")
        log.info(f"Saved scaled items to:  {ITEMS_SCALED}")

    log.info("=== Preprocessing complete ===")
    return items_clean, items_scaled
