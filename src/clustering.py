"""
K-means clustering on EFA factor scores and autoencoder latent representations.
Silhouette coefficient is used to choose k; ARI measures agreement between methods.
"""

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.cluster import KMeans  # Pedregosa et al. (2011)
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA as SkPCA

from config import (
    CLUSTER_K_RANGE, CLUSTER_N_INIT,
    OUTPUTS_FIGURES, OUTPUTS_TABLES,
    FIGURE_DPI, FIGURE_FORMAT,
)

log = logging.getLogger(__name__)

FIG_DIR = OUTPUTS_FIGURES / "clustering"


def silhouette_sweep(
    representations: pd.DataFrame,
    k_range=CLUSTER_K_RANGE,
    n_init: int = CLUSTER_N_INIT,
    random_seed: int = 42,
    label: str = "method",
) -> pd.DataFrame:
    """Compute silhouette coefficient for each k in k_range."""
    results = []
    X = representations.values

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=random_seed)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        results.append({"k": k, "silhouette": round(sil, 6), "method": label})
        log.info(f"{label} | k={k}: silhouette={sil:.4f}")

    return pd.DataFrame(results)


def plot_silhouette_comparison(
    sil_efa: pd.DataFrame,
    sil_ae: pd.DataFrame,
    save: bool = True,
) -> None:
    """Silhouette curves for EFA and AE on the same plot."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sil_efa["k"], sil_efa["silhouette"],
            "o-", color="steelblue", linewidth=2, markersize=7, label="EFA factor scores")
    ax.plot(sil_ae["k"],  sil_ae["silhouette"],
            "s--", color="tomato", linewidth=2, markersize=7, label="AE latent space")

    ax.set_xlabel("Number of clusters (k)", fontsize=11)
    ax.set_ylabel("Silhouette Coefficient", fontsize=11)
    ax.set_title("Cluster Quality: EFA vs Autoencoder\n(higher = better-separated clusters)", fontsize=11)
    ax.legend(fontsize=10)
    ax.set_xticks(list(CLUSTER_K_RANGE))
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save:
        fig.savefig(
            FIG_DIR / f"silhouette_comparison.{FIGURE_FORMAT}",
            dpi=FIGURE_DPI, bbox_inches="tight",
        )
        log.info("Saved silhouette_comparison.png")
    plt.show()


def fit_kmeans(
    representations: pd.DataFrame,
    k: int,
    n_init: int = CLUSTER_N_INIT,
    random_seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Fit K-means at a given k and return (labels, silhouette)."""
    X = representations.values
    km = KMeans(n_clusters=k, n_init=n_init, random_state=random_seed)
    labels = km.fit_predict(X)
    sil = silhouette_score(X, labels)
    log.info(f"K-means (k={k}): silhouette={sil:.4f}")
    return labels, sil


def _project_to_2d(representations: pd.DataFrame) -> np.ndarray:
    """Project to 2D via PCA if dimensionality > 2, for visualisation only."""
    X = representations.values
    if X.shape[1] == 2:
        return X
    pca = SkPCA(n_components=2)
    return pca.fit_transform(X)


def plot_cluster_scatter(
    representations: pd.DataFrame,
    labels: np.ndarray,
    title: str,
    fname: str,
    save: bool = True,
) -> None:
    """2D scatter of cluster assignments. PCA used for projection if ndim > 2."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X2 = _project_to_2d(representations)
    k  = len(np.unique(labels))

    palette = plt.cm.tab10(np.linspace(0, 0.9, k))
    fig, ax = plt.subplots(figsize=(6, 5))

    for cluster_id in range(k):
        mask = labels == cluster_id
        ax.scatter(X2[mask, 0], X2[mask, 1],
                   color=palette[cluster_id], alpha=0.35, s=10,
                   label=f"Cluster {cluster_id + 1}", rasterized=True)

    n_dims = representations.shape[1]
    x_label = "Dim 1" if n_dims == 2 else "PC1 (visualisation only)"
    y_label = "Dim 2" if n_dims == 2 else "PC2 (visualisation only)"
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel(y_label, fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, markerscale=2)
    ax.tick_params(labelsize=8)

    plt.tight_layout()
    if save:
        fig.savefig(FIG_DIR / fname, dpi=FIGURE_DPI, bbox_inches="tight")
        log.info(f"Saved {fname}")
    plt.show()


def plot_cluster_comparison(
    representations_efa: pd.DataFrame,
    labels_efa: np.ndarray,
    representations_ae: pd.DataFrame,
    labels_ae: np.ndarray,
    k: int,
    ari: float,
    save: bool = True,
) -> None:
    """Side-by-side cluster scatter: EFA (left) vs AE (right)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X_efa = _project_to_2d(representations_efa)
    X_ae  = _project_to_2d(representations_ae)
    palette = plt.cm.tab10(np.linspace(0, 0.9, k))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, X2, labels, name in [
        (axes[0], X_efa, labels_efa, "EFA Factor Scores"),
        (axes[1], X_ae,  labels_ae,  "AE Latent Space"),
    ]:
        n_dims = representations_efa.shape[1] if name.startswith("EFA") else representations_ae.shape[1]
        for cid in range(k):
            mask = labels == cid
            ax.scatter(X2[mask, 0], X2[mask, 1],
                       color=palette[cid], alpha=0.35, s=10,
                       label=f"Cluster {cid+1}", rasterized=True)
        x_label = "Dim 1" if n_dims == 2 else "PC1 (vis.)"
        y_label = "Dim 2" if n_dims == 2 else "PC2 (vis.)"
        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        ax.set_title(name, fontsize=11)
        ax.legend(fontsize=8, markerscale=2)
        ax.tick_params(labelsize=8)

    fig.suptitle(
        f"K-means Cluster Comparison (k={k})\nAdjusted Rand Index = {ari:.4f}",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()

    if save:
        fig.savefig(
            FIG_DIR / f"cluster_comparison_k{k}.{FIGURE_FORMAT}",
            dpi=FIGURE_DPI, bbox_inches="tight",
        )
        log.info(f"Saved cluster_comparison_k{k}.png")
    plt.show()


def cluster_composition_table(labels: np.ndarray, method: str, k: int) -> pd.DataFrame:
    """Count and percentage of participants per cluster."""
    n = len(labels)
    rows = []
    for cid in range(k):
        count = (labels == cid).sum()
        rows.append({"method": method, "cluster": cid + 1, "n": count, "pct": round(100 * count / n, 1)})
    return pd.DataFrame(rows)


def run_clustering(
    efa_scores: pd.DataFrame,
    ae_latent: pd.DataFrame,
    k: int | None = None,
    save: bool = True,
) -> dict:
    """
    Run clustering on both representation spaces and compare.
    If k is None, the value with the best EFA silhouette score is used.
    """
    log.info("=== Starting clustering pipeline ===")

    sil_efa = silhouette_sweep(efa_scores, label="EFA")
    sil_ae  = silhouette_sweep(ae_latent,  label="AE")
    plot_silhouette_comparison(sil_efa, sil_ae, save=save)

    if k is None:
        k = int(sil_efa.loc[sil_efa["silhouette"].idxmax(), "k"])
        log.info(f"Auto-selected k={k} (best EFA silhouette)")
    else:
        log.info(f"Using specified k={k}")

    labels_efa, sil_score_efa = fit_kmeans(efa_scores, k, random_seed=42)
    labels_ae,  sil_score_ae  = fit_kmeans(ae_latent,  k, random_seed=42)

    ari = adjusted_rand_score(labels_efa, labels_ae)
    log.info(f"ARI (EFA vs AE): {ari:.4f}")

    plot_cluster_scatter(efa_scores, labels_efa,
                         f"EFA Clusters (k={k}, silhouette={sil_score_efa:.3f})",
                         f"clusters_efa_k{k}.{FIGURE_FORMAT}", save=save)
    plot_cluster_scatter(ae_latent, labels_ae,
                         f"AE Clusters (k={k}, silhouette={sil_score_ae:.3f})",
                         f"clusters_ae_k{k}.{FIGURE_FORMAT}", save=save)
    plot_cluster_comparison(efa_scores, labels_efa, ae_latent, labels_ae, k, ari, save=save)

    comp_efa = cluster_composition_table(labels_efa, "EFA", k)
    comp_ae  = cluster_composition_table(labels_ae,  "AE",  k)
    comp     = pd.concat([comp_efa, comp_ae], ignore_index=True)

    if save:
        sil_efa.to_csv(OUTPUTS_TABLES / "silhouette_efa.csv", index=False)
        sil_ae.to_csv(OUTPUTS_TABLES  / "silhouette_ae.csv",  index=False)
        comp.to_csv(OUTPUTS_TABLES    / f"cluster_composition_k{k}.csv", index=False)
        pd.DataFrame([{
            "k":              k,
            "silhouette_efa": round(sil_score_efa, 6),
            "silhouette_ae":  round(sil_score_ae,  6),
            "ari_efa_vs_ae":  round(ari, 6),
        }]).to_csv(OUTPUTS_TABLES / f"clustering_summary_k{k}.csv", index=False)
        log.info("Clustering tables saved.")

    log.info("=== Clustering pipeline complete ===")
    return {
        "k":              k,
        "sil_efa":        sil_efa,
        "sil_ae":         sil_ae,
        "labels_efa":     labels_efa,
        "labels_ae":      labels_ae,
        "silhouette_efa": sil_score_efa,
        "silhouette_ae":  sil_score_ae,
        "ari":            ari,
        "composition":    comp,
    }
