"""EFA pipeline: factorability checks, parallel analysis, model fitting, and score extraction."""

import logging
import numpy as np
import pandas as pd
from pathlib import Path

from factor_analyzer import FactorAnalyzer  # Biggs (2024)
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo

from config import (
    EFA_ROTATION, EFA_N_ITERS_PA, EFA_RANDOM_SEED,
    ALL_ITEMS, SCALE_MEMBERSHIP,
    OUTPUTS_TABLES, OUTPUTS_LOGS,
)

log = logging.getLogger(__name__)


def check_factorability(items_scaled: pd.DataFrame) -> dict:
    """Bartlett's test and KMO — confirm the correlation matrix is suitable for EFA."""
    chi2, p = calculate_bartlett_sphericity(items_scaled)
    kmo_per_item, kmo_overall = calculate_kmo(items_scaled)

    results = {
        "bartlett_chi2": chi2,
        "bartlett_p":    p,
        "kmo_overall":   kmo_overall,
    }

    log.info(f"Bartlett sphericity: chi2={chi2:.2f}, p={p:.4e}")
    log.info(f"KMO overall: {kmo_overall:.4f}")

    if p >= 0.05:
        log.warning("Bartlett p >= 0.05 — correlation matrix may not be suitable for EFA.")
    if kmo_overall < 0.60:
        log.warning(f"KMO={kmo_overall:.3f} < 0.60 — sampling may be inadequate for EFA.")

    return results


def parallel_analysis(
    items_scaled: pd.DataFrame,
    n_factors_max: int = 10,
    n_iters: int = EFA_N_ITERS_PA,
    percentile: int = 95,
    random_seed: int = EFA_RANDOM_SEED,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Parallel analysis to select the number of factors. Returns (n_factors, real_eigenvalues, random_thresholds)."""
    rng = np.random.default_rng(random_seed)
    X = items_scaled.values
    n, p = X.shape

    corr_real = np.corrcoef(X, rowvar=False)
    eigvals_real = np.linalg.eigvalsh(corr_real)[::-1]  # descending order

    # permute each column separately to keep marginal distributions intact
    random_eigvals = np.zeros((n_iters, p))
    for i in range(n_iters):
        X_rand = np.column_stack([rng.permutation(X[:, j]) for j in range(p)])
        corr_rand = np.corrcoef(X_rand, rowvar=False)
        random_eigvals[i] = np.linalg.eigvalsh(corr_rand)[::-1]

    thresh = np.percentile(random_eigvals, percentile, axis=0)

    n_factors_max_eval = min(n_factors_max, p)
    retain = eigvals_real[:n_factors_max_eval] > thresh[:n_factors_max_eval]
    n_factors = max(1, int(retain.sum()))

    log.info(f"Parallel analysis ({n_iters} iterations, {percentile}th percentile)")
    log.info(f"Suggested number of factors: {n_factors}")

    for i in range(n_factors_max_eval):
        flag = "<-- retain" if i < n_factors else ""
        log.info(
            f"  Factor {i+1}: real={eigvals_real[i]:.4f}, "
            f"random_p{percentile}={thresh[i]:.4f} {flag}"
        )

    return n_factors, eigvals_real[:n_factors_max_eval], thresh[:n_factors_max_eval]


def fit_efa(
    items_scaled: pd.DataFrame,
    n_factors: int,
    rotation: str = EFA_ROTATION,
) -> FactorAnalyzer:
    """Fit EFA with the specified rotation and return the fitted FactorAnalyzer."""
    fa = FactorAnalyzer(n_factors=n_factors, rotation=rotation, method="minres")
    fa.fit(items_scaled)
    log.info(f"EFA fitted: {n_factors} factors, rotation={rotation}")
    return fa


def get_loadings(fa: FactorAnalyzer, items: list[str] = ALL_ITEMS) -> pd.DataFrame:
    """Return factor loadings as a labelled DataFrame (items × factors)."""
    loadings = fa.loadings_
    n_factors = loadings.shape[1]
    cols = [f"F{i+1}" for i in range(n_factors)]
    df = pd.DataFrame(loadings, index=items, columns=cols)
    df.index.name = "item"
    df["scale"] = df.index.map(SCALE_MEMBERSHIP)
    return df


def get_communalities(fa: FactorAnalyzer, items: list[str] = ALL_ITEMS) -> pd.DataFrame:
    """Return communalities per item."""
    comm = fa.get_communalities()
    df = pd.DataFrame({"item": items, "communality": comm})
    df["scale"] = df["item"].map(SCALE_MEMBERSHIP)
    return df.set_index("item")


def get_factor_scores(
    fa: FactorAnalyzer,
    items_scaled: pd.DataFrame,
) -> pd.DataFrame:
    """Return factor scores for all participants."""
    scores = fa.transform(items_scaled)
    n_factors = scores.shape[1]
    cols = [f"F{i+1}" for i in range(n_factors)]
    df = pd.DataFrame(scores, columns=cols, index=items_scaled.index)
    log.info(f"Factor scores derived: shape={df.shape}")
    return df


def get_variance_explained(fa: FactorAnalyzer) -> pd.DataFrame:
    """SS loadings, proportion of variance, and cumulative variance per factor."""
    var = fa.get_factor_variance()
    n_factors = var[0].shape[0]
    df = pd.DataFrame({
        "factor":       [f"F{i+1}" for i in range(n_factors)],
        "ss_loadings":  var[0].round(4),
        "prop_var":     var[1].round(4),
        "cumulative":   var[2].round(4),
    })
    return df.set_index("factor")


def make_item_factor_table(
    loadings_df: pd.DataFrame,
    threshold: float = 0.30,
) -> pd.DataFrame:
    """Primary factor assignment per item, with cross-loadings above threshold flagged."""
    factor_cols = [c for c in loadings_df.columns if c.startswith("F")]
    rows = []
    for item in loadings_df.index:
        row_loads = loadings_df.loc[item, factor_cols]
        primary_f = row_loads.abs().idxmax()
        primary_l = row_loads[primary_f]
        cross = [
            f"{f}={row_loads[f]:.2f}"
            for f in factor_cols
            if f != primary_f and abs(row_loads[f]) >= threshold
        ]
        rows.append({
            "item":           item,
            "scale":          loadings_df.loc[item, "scale"],
            "primary_factor": primary_f,
            "primary_loading": round(primary_l, 3),
            "cross_loadings": "; ".join(cross) if cross else "—",
        })
    return pd.DataFrame(rows).set_index("item")


def run_efa_pipeline(
    items_scaled: pd.DataFrame,
    save: bool = True,
) -> dict:
    """Run the full EFA pipeline and return all results as a dict."""
    log.info("=== Starting EFA pipeline ===")

    factorability = check_factorability(items_scaled)
    n_factors, real_eigs, rand_eigs = parallel_analysis(items_scaled)
    fa = fit_efa(items_scaled, n_factors)

    loadings      = get_loadings(fa)
    communalities = get_communalities(fa)
    scores        = get_factor_scores(fa, items_scaled)
    var_exp       = get_variance_explained(fa)
    item_table    = make_item_factor_table(loadings)

    log.info("\nVariance explained per factor:")
    log.info(var_exp.to_string())

    if save:
        loadings.to_csv(OUTPUTS_TABLES / "efa_loadings.csv")
        communalities.to_csv(OUTPUTS_TABLES / "efa_communalities.csv")
        scores.to_csv(OUTPUTS_TABLES / "efa_factor_scores.csv")
        var_exp.to_csv(OUTPUTS_TABLES / "efa_variance_explained.csv")
        item_table.to_csv(OUTPUTS_TABLES / "efa_item_factor_table.csv")
        log.info("EFA tables saved to outputs/tables/")

    log.info("=== EFA pipeline complete ===")

    return {
        "factorability":      factorability,
        "n_factors":          n_factors,
        "real_eigenvalues":   real_eigs,
        "random_eigenvalues": rand_eigs,
        "fa":                 fa,
        "loadings":           loadings,
        "communalities":      communalities,
        "factor_scores":      scores,
        "variance_explained": var_exp,
        "item_factor_table":  item_table,
    }
