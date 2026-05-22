"""
Stability analysis via repeated subsampling.

For each of 30 iterations, 80% of participants are sampled and the full
analysis pipeline is rerun. ARI is computed against the full-data cluster
solution to measure how much the structure changes.

Three conditions are compared:
  - EFA refitted on each subsample (deterministic, so variance = data only)
  - AE retrained with a fixed seed (data variance only, training held constant)
  - AE retrained with a different seed each iteration (data + training variance)

Keeping these separate makes it possible to tell apart instability that comes
from the data vs instability that comes from the model's random initialisation.
"""

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans  # Pedregosa et al. (2011)
from sklearn.metrics import adjusted_rand_score, silhouette_score

from factor_analyzer import FactorAnalyzer
import torch

from config import (
    STABILITY_N_ITER, STABILITY_SUBSAMPLE, STABILITY_RANDOM_SEED,
    EFA_ROTATION,
    AE_HIDDEN_DIM, AE_EPOCHS, AE_LEARNING_RATE, AE_BATCH_SIZE,
    CLUSTER_N_INIT,
    OUTPUTS_FIGURES, OUTPUTS_TABLES,
    FIGURE_DPI, FIGURE_FORMAT,
)
from autoencoder_model import ShallowAutoencoder, train_one_run, get_latent_representations

log = logging.getLogger(__name__)

FIG_DIR = OUTPUTS_FIGURES / "stability"


def _fit_efa_get_scores(
    X_sub: pd.DataFrame,
    n_factors: int,
    rotation: str = EFA_ROTATION,
) -> np.ndarray | None:
    """Fit EFA on a subsample and return factor scores. Returns None if fitting fails."""
    try:
        fa = FactorAnalyzer(n_factors=n_factors, rotation=rotation, method="minres")
        fa.fit(X_sub)
        return fa.transform(X_sub)
    except Exception as e:
        log.warning(f"EFA subsample failed: {e}")
        return None


def stability_efa(
    items_scaled: pd.DataFrame,
    n_factors: int,
    k_clusters: int,
    full_labels: np.ndarray,
    n_iter: int = STABILITY_N_ITER,
    subsample_frac: float = STABILITY_SUBSAMPLE,
    base_seed: int = STABILITY_RANDOM_SEED,
) -> pd.DataFrame:
    """
    EFA cluster stability under repeated subsampling.
    For each iteration: draw 80% subsample, refit EFA, cluster, compute ARI
    against the full-data cluster labels on the same rows.
    """
    log.info(f"EFA stability: {n_iter} iterations, subsample={subsample_frac:.0%}")
    rng = np.random.default_rng(base_seed)
    n   = len(items_scaled)
    rows = []

    for it in range(n_iter):
        idx = rng.choice(n, size=int(n * subsample_frac), replace=False)
        X_sub = items_scaled.iloc[idx].reset_index(drop=True)

        scores_sub = _fit_efa_get_scores(X_sub, n_factors)
        if scores_sub is None:
            continue

        km = KMeans(n_clusters=k_clusters, n_init=CLUSTER_N_INIT, random_state=42)
        labels_sub = km.fit_predict(scores_sub)

        ari = adjusted_rand_score(full_labels[idx], labels_sub)
        sil = silhouette_score(scores_sub, labels_sub) if len(np.unique(labels_sub)) > 1 else np.nan
        rows.append({"iter": it, "ari": ari, "silhouette": sil})

    df = pd.DataFrame(rows)
    log.info(f"EFA stability — ARI: mean={df['ari'].mean():.4f}, std={df['ari'].std():.4f}")
    return df


def _fit_ae_get_latent(
    X_sub: np.ndarray,
    bottleneck_dim: int,
    seed: int,
) -> np.ndarray:
    """Train AE on a subsample and return latent representations."""
    X_df = pd.DataFrame(X_sub)
    model, _ = train_one_run(
        X_sub, bottleneck_dim=bottleneck_dim, seed=seed,
        epochs=AE_EPOCHS, lr=AE_LEARNING_RATE, batch_size=AE_BATCH_SIZE,
    )
    latent = get_latent_representations(model, X_df, bottleneck_dim)
    return latent.values


def stability_ae(
    items_scaled: pd.DataFrame,
    bottleneck_dim: int,
    k_clusters: int,
    full_labels: np.ndarray,
    n_iter: int = STABILITY_N_ITER,
    subsample_frac: float = STABILITY_SUBSAMPLE,
    base_seed: int = STABILITY_RANDOM_SEED,
    fixed_ae_seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    AE cluster stability under repeated subsampling. Returns two DataFrames:

    df_fixed   — AE seed fixed across iterations (data variance only, comparable to EFA)
    df_varying — AE seed changes each iteration (data + training variance combined)
    """
    log.info(f"AE stability: {n_iter} iterations, subsample={subsample_frac:.0%}")
    rng = np.random.default_rng(base_seed)
    n   = len(items_scaled)
    X   = items_scaled.values.astype(np.float32)

    rows_fixed   = []
    rows_varying = []

    for it in range(n_iter):
        idx   = rng.choice(n, size=int(n * subsample_frac), replace=False)
        X_sub = X[idx]

        # fixed seed run — isolates data variability
        latent_fixed = _fit_ae_get_latent(X_sub, bottleneck_dim, seed=fixed_ae_seed)
        km = KMeans(n_clusters=k_clusters, n_init=CLUSTER_N_INIT, random_state=42)
        labels_fixed = km.fit_predict(latent_fixed)
        ari_fixed = adjusted_rand_score(full_labels[idx], labels_fixed)
        sil_fixed = silhouette_score(latent_fixed, labels_fixed) if len(np.unique(labels_fixed)) > 1 else np.nan
        rows_fixed.append({"iter": it, "ari": ari_fixed, "silhouette": sil_fixed})

        # varying seed run — adds training stochasticity on top of data variability
        ae_seed_vary = fixed_ae_seed + it + 1
        latent_vary  = _fit_ae_get_latent(X_sub, bottleneck_dim, seed=ae_seed_vary)
        km2 = KMeans(n_clusters=k_clusters, n_init=CLUSTER_N_INIT, random_state=42)
        labels_vary = km2.fit_predict(latent_vary)
        ari_vary = adjusted_rand_score(full_labels[idx], labels_vary)
        sil_vary = silhouette_score(latent_vary, labels_vary) if len(np.unique(labels_vary)) > 1 else np.nan
        rows_varying.append({"iter": it, "ari": ari_vary, "silhouette": sil_vary})

        if (it + 1) % 10 == 0:
            log.info(f"  Iteration {it+1}/{n_iter} done")

    df_fixed   = pd.DataFrame(rows_fixed)
    df_varying = pd.DataFrame(rows_varying)

    log.info(f"AE stability (fixed seed)   — ARI: mean={df_fixed['ari'].mean():.4f}, std={df_fixed['ari'].std():.4f}")
    log.info(f"AE stability (varying seed) — ARI: mean={df_varying['ari'].mean():.4f}, std={df_varying['ari'].std():.4f}")

    return df_fixed, df_varying


def plot_stability_distributions(
    efa_stability: pd.DataFrame,
    ae_fixed: pd.DataFrame,
    ae_varying: pd.DataFrame,
    k: int,
    save: bool = True,
) -> None:
    """Violin + strip plots of ARI distributions across the three stability conditions."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.concat([
        efa_stability[["ari"]].assign(condition="EFA\n(data only)"),
        ae_fixed[["ari"]].assign(condition="AE fixed seed\n(data only)"),
        ae_varying[["ari"]].assign(condition="AE varying seed\n(data + training)"),
    ], ignore_index=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    palette = {
        "EFA\n(data only)":                  "steelblue",
        "AE fixed seed\n(data only)":         "tomato",
        "AE varying seed\n(data + training)": "darkorange",
    }

    sns.violinplot(data=df, x="condition", y="ari", ax=ax,
                   palette=palette, inner=None, alpha=0.5)
    sns.stripplot(data=df, x="condition", y="ari", ax=ax,
                  palette=palette, size=4, jitter=True, alpha=0.7)

    ax.axhline(1.0, color="grey", linestyle="--", linewidth=0.8)
    ax.axhline(0.0, color="grey", linestyle=":",  linewidth=0.8)
    ax.set_xlabel("")
    ax.set_ylabel("Adjusted Rand Index (ARI)", fontsize=11)
    ax.set_title(
        f"Cluster Stability Under Subsampling (k={k}, {len(efa_stability)} iterations)\n"
        "ARI = 1.0: identical to full-data clusters; ARI = 0: random agreement",
        fontsize=11,
    )
    ax.tick_params(labelsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save:
        fig.savefig(
            FIG_DIR / f"stability_ari_distributions_k{k}.{FIGURE_FORMAT}",
            dpi=FIGURE_DPI, bbox_inches="tight",
        )
        log.info(f"Saved stability_ari_distributions_k{k}.png")
    plt.show()


def plot_ari_over_iterations(
    efa_stability: pd.DataFrame,
    ae_fixed: pd.DataFrame,
    ae_varying: pd.DataFrame,
    k: int,
    save: bool = True,
) -> None:
    """Line plot of ARI per iteration — shows if instability is systematic or random."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(efa_stability["iter"], efa_stability["ari"],
            "o-", color="steelblue", alpha=0.7, markersize=4, label="EFA (data only)")
    ax.plot(ae_fixed["iter"], ae_fixed["ari"],
            "s--", color="tomato", alpha=0.7, markersize=4, label="AE fixed seed")
    ax.plot(ae_varying["iter"], ae_varying["ari"],
            "^:", color="darkorange", alpha=0.7, markersize=4, label="AE varying seed")

    ax.set_xlabel("Subsample iteration", fontsize=10)
    ax.set_ylabel("ARI", fontsize=10)
    ax.set_title(f"ARI per Subsample Iteration (k={k})", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    if save:
        fig.savefig(
            FIG_DIR / f"stability_ari_iterations_k{k}.{FIGURE_FORMAT}",
            dpi=FIGURE_DPI, bbox_inches="tight",
        )
        log.info(f"Saved stability_ari_iterations_k{k}.png")
    plt.show()


def make_stability_summary(
    efa_stability: pd.DataFrame,
    ae_fixed: pd.DataFrame,
    ae_varying: pd.DataFrame,
    k: int,
) -> pd.DataFrame:
    """Summary table of mean, std, min, max ARI per condition."""
    def stats(df):
        return {
            "mean_ari": round(df["ari"].mean(), 4),
            "std_ari":  round(df["ari"].std(),  4),
            "min_ari":  round(df["ari"].min(),  4),
            "max_ari":  round(df["ari"].max(),  4),
        }

    summary = pd.DataFrame([
        {"condition": "EFA (data variability only)",           **stats(efa_stability)},
        {"condition": "AE fixed seed (data variability only)",  **stats(ae_fixed)},
        {"condition": "AE varying seed (data + training noise)", **stats(ae_varying)},
    ]).set_index("condition")

    log.info("\nStability summary:\n" + summary.to_string())
    return summary


def run_stability(
    items_scaled: pd.DataFrame,
    n_factors: int,
    bottleneck_dim: int,
    k_clusters: int,
    full_labels_efa: np.ndarray,
    full_labels_ae: np.ndarray,
    save: bool = True,
) -> dict:
    """
    Run the full stability pipeline.
    full_labels_efa / full_labels_ae are the cluster labels from the full-data fit,
    used as reference when computing ARI on each subsample.
    """
    log.info("=== Starting stability analysis ===")

    efa_stab = stability_efa(items_scaled, n_factors, k_clusters, full_labels_efa)
    ae_fixed, ae_varying = stability_ae(items_scaled, bottleneck_dim, k_clusters, full_labels_ae)

    plot_stability_distributions(efa_stab, ae_fixed, ae_varying, k_clusters, save=save)
    plot_ari_over_iterations(efa_stab, ae_fixed, ae_varying, k_clusters, save=save)

    summary = make_stability_summary(efa_stab, ae_fixed, ae_varying, k_clusters)

    if save:
        efa_stab.to_csv(OUTPUTS_TABLES  / f"stability_efa_k{k_clusters}.csv", index=False)
        ae_fixed.to_csv(OUTPUTS_TABLES  / f"stability_ae_fixed_k{k_clusters}.csv", index=False)
        ae_varying.to_csv(OUTPUTS_TABLES / f"stability_ae_varying_k{k_clusters}.csv", index=False)
        summary.to_csv(OUTPUTS_TABLES   / f"stability_summary_k{k_clusters}.csv")
        log.info("Stability tables saved.")

    log.info("=== Stability analysis complete ===")
    return {
        "efa_stability": efa_stab,
        "ae_fixed":      ae_fixed,
        "ae_varying":    ae_varying,
        "summary":       summary,
    }
