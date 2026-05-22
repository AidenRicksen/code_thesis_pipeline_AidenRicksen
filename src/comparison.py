"""
Compares EFA and autoencoder representations at three levels:
  - item level: loading/weight heatmaps and Tucker's Congruence Coefficient
  - participant level: Spearman correlations between factor scores and latent vectors
  - cluster level: ARI between cluster assignments from both spaces
"""

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.stats import spearmanr  # Virtanen et al. (2020)
from scipy.optimize import linear_sum_assignment
from pathlib import Path

from config import (
    ALL_ITEMS, PSS_ITEMS, GAD_ITEMS, PHQ_ITEMS,
    SCALE_MEMBERSHIP,
    OUTPUTS_FIGURES, OUTPUTS_TABLES,
    FIGURE_DPI, FIGURE_FORMAT,
)

log = logging.getLogger(__name__)

FIG_DIR = OUTPUTS_FIGURES / "comparison"


def align_dimensions(
    efa_loadings: pd.DataFrame,
    ae_weights: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Match EFA factors to AE dimensions by maximum absolute Spearman correlation.
    The Hungarian algorithm finds the best one-to-one assignment, then signs
    are flipped so the dominant item loads positively on both sides.
    Returns aligned copies of both matrices.
    """
    efa_cols = [c for c in efa_loadings.columns if c.startswith("F")]
    ae_cols  = [c for c in ae_weights.columns   if c.startswith("Z")]

    n_efa = len(efa_cols)
    n_ae  = len(ae_cols)
    n     = min(n_efa, n_ae)

    corr_matrix = np.zeros((n_efa, n_ae))
    for i, fc in enumerate(efa_cols):
        for j, zc in enumerate(ae_cols):
            r, _ = spearmanr(efa_loadings[fc], ae_weights[zc])
            corr_matrix[i, j] = abs(r)

    row_ind, col_ind = linear_sum_assignment(-corr_matrix[:n, :n])
    ae_order = list(col_ind) + [j for j in range(n_ae) if j not in col_ind]

    ae_aligned = ae_weights[[ae_cols[j] for j in ae_order]].copy()
    ae_aligned.columns = [f"Z{i+1}" for i in range(n_ae)]

    for i in range(n):
        r, _ = spearmanr(efa_loadings[efa_cols[i]], ae_aligned[f"Z{i+1}"])
        if r < 0:
            ae_aligned[f"Z{i+1}"] = -ae_aligned[f"Z{i+1}"]
            log.info(f"Flipped sign of Z{i+1} (r={r:.3f} with F{i+1})")

    log.info(f"AE column order after alignment: {[ae_cols[j] for j in ae_order]}")
    return efa_loadings.copy(), ae_aligned


def plot_side_by_side_heatmaps(
    efa_loadings: pd.DataFrame,
    ae_weights: pd.DataFrame,
    n_dims: int,
    save: bool = True,
) -> None:
    """Side-by-side heatmaps of EFA loadings and AE encoder weights on the same colour scale."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    efa_cols = [f"F{i+1}" for i in range(n_dims)]
    ae_cols  = [f"Z{i+1}" for i in range(n_dims)]

    efa_mat = efa_loadings[efa_cols]
    ae_mat  = ae_weights[ae_cols]

    # shared colour scale so visual comparison is fair
    vmax = max(efa_mat.abs().values.max(), ae_mat.abs().values.max())
    vmax = round(vmax + 0.05, 1)

    scale_colors = {"PSS": "#2196F3", "GAD": "#FF9800", "PHQ": "#4CAF50"}
    row_colors   = [scale_colors[SCALE_MEMBERSHIP[item]] for item in ALL_ITEMS]
    boundaries   = [len(PSS_ITEMS), len(PSS_ITEMS) + len(GAD_ITEMS)]

    fig, axes = plt.subplots(1, 2, figsize=(5 * n_dims, 11), sharey=True)

    heatmap_kwargs = dict(
        annot=True, fmt=".2f", annot_kws={"size": 8},
        cmap="RdBu_r", vmin=-vmax, vmax=vmax, center=0,
        linewidths=0.4, linecolor="#eeeeee",
        cbar_kws={"shrink": 0.5},
    )

    sns.heatmap(efa_mat, ax=axes[0], **heatmap_kwargs)
    axes[0].set_title("EFA Factor Loadings\n(oblimin rotation)", fontsize=11, pad=8)
    axes[0].set_xlabel("Factor", fontsize=10)

    sns.heatmap(ae_mat, ax=axes[1], **heatmap_kwargs)
    axes[1].set_title(
        "Autoencoder Encoder Weights\n(item contribution patterns)",
        fontsize=11, pad=8,
    )
    axes[1].set_xlabel("Latent dimension", fontsize=10)

    for ax in axes:
        for tick_label, color in zip(ax.get_yticklabels(), row_colors):
            tick_label.set_color(color)
            tick_label.set_fontweight("bold")
            tick_label.set_fontsize(9)
        for b in boundaries:
            ax.axhline(b, color="black", linewidth=1.5)

    patches = [mpatches.Patch(color=c, label=s) for s, c in scale_colors.items()]
    axes[0].legend(handles=patches, loc="lower right", fontsize=8, title="Scale")

    fig.suptitle(
        f"Structural Comparison: EFA vs Autoencoder (k={n_dims})\n"
        f"Dimensions aligned by maximum Spearman correlation",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()

    if save:
        fig.savefig(
            FIG_DIR / f"comparison_heatmaps_k{n_dims}.{FIGURE_FORMAT}",
            dpi=FIGURE_DPI, bbox_inches="tight",
        )
        log.info(f"Saved comparison_heatmaps_k{n_dims}.png")
    plt.show()


def compute_dimension_correlations(
    efa_loadings: pd.DataFrame,
    ae_weights: pd.DataFrame,
    n_dims: int,
) -> pd.DataFrame:
    """
    Spearman correlation between each aligned EFA-AE dimension pair across items.
    Measures whether items with high EFA loadings also get high encoder weights.
    """
    rows = []
    for i in range(n_dims):
        fc = f"F{i+1}"
        zc = f"Z{i+1}"
        if fc in efa_loadings.columns and zc in ae_weights.columns:
            r, p = spearmanr(efa_loadings[fc], ae_weights[zc])
            rows.append({
                "efa_dim":    fc,
                "ae_dim":     zc,
                "spearman_r": round(r, 4),
                "p_value":    round(p, 4),
            })
    df = pd.DataFrame(rows)
    log.info("Dimension-level Spearman correlations:\n" + df.to_string(index=False))
    return df


def plot_dimension_correlations(
    corr_df: pd.DataFrame,
    n_dims: int,
    save: bool = True,
) -> None:
    """Bar chart of Spearman r per aligned dimension pair."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(max(5, n_dims * 1.5), 4))
    colors = ["steelblue" if r >= 0 else "tomato" for r in corr_df["spearman_r"]]
    labels = [f"F{i+1}↔Z{i+1}" for i in range(len(corr_df))]

    bars = ax.bar(labels, corr_df["spearman_r"], color=colors, edgecolor="white", width=0.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(0.70, color="grey", linestyle="--", linewidth=1, label="r=0.70 reference")

    for bar, r in zip(bars, corr_df["spearman_r"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01 * np.sign(r),
                f"{r:.3f}", ha="center", va="bottom" if r >= 0 else "top", fontsize=9)

    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Spearman r", fontsize=10)
    ax.set_title("EFA Factor ↔ AE Dimension Alignment\n(item-level Spearman correlations)", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save:
        fig.savefig(
            FIG_DIR / f"comparison_dimension_correlations_k{n_dims}.{FIGURE_FORMAT}",
            dpi=FIGURE_DPI, bbox_inches="tight",
        )
        log.info(f"Saved comparison_dimension_correlations_k{n_dims}.png")
    plt.show()


def plot_item_scatter_per_dim(
    efa_loadings: pd.DataFrame,
    ae_weights: pd.DataFrame,
    n_dims: int,
    save: bool = True,
) -> None:
    """
    Scatter plot per dimension: EFA loading (x) vs AE encoder weight (y), one point per item.
    A tight positive diagonal means both methods weight items similarly on that dimension.
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    scale_colors = {"PSS": "#2196F3", "GAD": "#FF9800", "PHQ": "#4CAF50"}

    fig, axes = plt.subplots(1, n_dims, figsize=(4.5 * n_dims, 4.5))
    if n_dims == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        fc = f"F{i+1}"
        zc = f"Z{i+1}"
        if fc not in efa_loadings.columns or zc not in ae_weights.columns:
            ax.axis("off")
            continue

        for item in ALL_ITEMS:
            color = scale_colors[SCALE_MEMBERSHIP[item]]
            ax.scatter(efa_loadings.loc[item, fc], ae_weights.loc[item, zc],
                       color=color, s=50, edgecolors="white", linewidth=0.5, zorder=3)
            ax.annotate(item, (efa_loadings.loc[item, fc], ae_weights.loc[item, zc]),
                        fontsize=6, alpha=0.7, xytext=(3, 3), textcoords="offset points")

        lim = max(abs(efa_loadings[fc]).max(), abs(ae_weights[zc]).max()) * 1.15
        ax.plot([-lim, lim], [-lim, lim], "k--", linewidth=0.8, alpha=0.5, label="identity")
        ax.axhline(0, color="grey", linewidth=0.5)
        ax.axvline(0, color="grey", linewidth=0.5)

        r, p = spearmanr(efa_loadings[fc], ae_weights[zc])
        ax.set_title(f"Dim {i+1}: F{i+1} vs Z{i+1}\nr={r:.3f}, p={p:.3f}", fontsize=10)
        ax.set_xlabel(f"EFA F{i+1} loading", fontsize=9)
        ax.set_ylabel(f"AE Z{i+1} weight", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)

    patches = [mpatches.Patch(color=c, label=s) for s, c in scale_colors.items()]
    axes[-1].legend(handles=patches, fontsize=8, loc="lower right")

    fig.suptitle("Item-Level: EFA Loading vs AE Encoder Weight per Dimension", fontsize=11, y=1.02)
    plt.tight_layout()

    if save:
        fig.savefig(
            FIG_DIR / f"comparison_item_scatter_k{n_dims}.{FIGURE_FORMAT}",
            dpi=FIGURE_DPI, bbox_inches="tight",
        )
        log.info(f"Saved comparison_item_scatter_k{n_dims}.png")
    plt.show()


def apply_alignment_to_latent(
    ae_latent: pd.DataFrame,
    ae_weights_orig: pd.DataFrame,
    ae_weights_aligned: pd.DataFrame,
) -> pd.DataFrame:
    """
    Apply the same column permutation and sign-flips that align_dimensions applied to
    ae_weights to the participant-level latent vectors, so factor scores and latent
    vectors are in the same dimensional order for comparison.
    """
    orig_cols    = [c for c in ae_weights_orig.columns    if c.startswith("Z")]
    aligned_cols = [c for c in ae_weights_aligned.columns if c.startswith("Z")]

    result = pd.DataFrame(index=ae_latent.index)
    for ac in aligned_cols:
        for oc in orig_cols:
            r, _ = spearmanr(ae_weights_aligned[ac], ae_weights_orig[oc])
            if abs(r) > 0.99:
                result[ac] = ae_latent[oc] * float(np.sign(r))
                break
    return result


def compute_participant_correlations(
    efa_factor_scores: pd.DataFrame,
    ae_latent_aligned: pd.DataFrame,
    n_dims: int,
) -> pd.DataFrame:
    """
    Spearman correlation between EFA factor scores and aligned AE latent vectors
    across all N participants. Measures whether participants occupy similar relative
    positions in both learned spaces.
    """
    rows = []
    for i in range(n_dims):
        fc = f"F{i+1}"
        zc = f"Z{i+1}"
        if fc in efa_factor_scores.columns and zc in ae_latent_aligned.columns:
            r, p = spearmanr(efa_factor_scores[fc], ae_latent_aligned[zc])
            rows.append({
                "efa_dim":    fc,
                "ae_dim":     zc,
                "spearman_r": round(r, 4),
                "p_value":    round(p, 4),
            })
    df = pd.DataFrame(rows)
    log.info("Participant-level Spearman correlations:\n" + df.to_string(index=False))
    return df


def plot_participant_scatter(
    efa_factor_scores: pd.DataFrame,
    ae_latent_aligned: pd.DataFrame,
    corr_df: pd.DataFrame,
    n_dims: int,
    save: bool = True,
) -> None:
    """
    Scatter plot per dimension pair: each point is one participant.
    X-axis: EFA factor score; Y-axis: aligned AE latent value.
    Spearman r and p are shown in the title of each panel.
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, n_dims, figsize=(4.5 * n_dims, 4.5))
    if n_dims == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        fc = f"F{i+1}"
        zc = f"Z{i+1}"
        if fc not in efa_factor_scores.columns or zc not in ae_latent_aligned.columns:
            ax.axis("off")
            continue

        ax.scatter(
            efa_factor_scores[fc], ae_latent_aligned[zc],
            alpha=0.15, s=8, color="steelblue", edgecolors="none",
        )

        row = corr_df[corr_df["efa_dim"] == fc]
        if not row.empty:
            r = row.iloc[0]["spearman_r"]
            p = row.iloc[0]["p_value"]
            p_str = "< .001" if p < 0.001 else f"= {p:.3f}"
            ax.set_title(f"F{i+1} vs Z{i+1}\nrₛ = {r:.3f}, p {p_str}", fontsize=10)

        ax.set_xlabel(f"EFA F{i+1} factor score", fontsize=9)
        ax.set_ylabel(f"AE Z{i+1} latent value", fontsize=9)
        ax.axhline(0, color="grey", linewidth=0.4)
        ax.axvline(0, color="grey", linewidth=0.4)
        ax.tick_params(labelsize=8)

    fig.suptitle(
        "Participant-Level: EFA Factor Scores vs AE Latent Representations",
        fontsize=11, y=1.02,
    )
    plt.tight_layout()

    if save:
        fig.savefig(
            FIG_DIR / f"comparison_participant_scatter_k{n_dims}.{FIGURE_FORMAT}",
            dpi=FIGURE_DPI, bbox_inches="tight",
        )
        log.info(f"Saved comparison_participant_scatter_k{n_dims}.png")
    plt.show()


def tuckers_congruence(a: np.ndarray, b: np.ndarray) -> float:
    """
    Tucker's Congruence Coefficient between two loading vectors.
    Formula: sum(a*b) / sqrt(sum(a^2) * sum(b^2))
    Thresholds (Lorenzo-Seva & ten Berge, 2006): >= 0.95 equivalent, >= 0.85 fair, < 0.85 poor.
    """
    num = np.dot(a, b)
    den = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(num / den) if den > 0 else 0.0


def compute_congruence_matrix(
    efa_loadings: pd.DataFrame,
    ae_weights: pd.DataFrame,
    n_dims: int,
) -> pd.DataFrame:
    """Full n_efa x n_ae TCC matrix, useful for checking alignment before assignment."""
    efa_cols = [f"F{i+1}" for i in range(n_dims)]
    ae_cols  = [f"Z{i+1}" for i in range(n_dims)]

    mat = np.zeros((n_dims, n_dims))
    for i, fc in enumerate(efa_cols):
        for j, zc in enumerate(ae_cols):
            if fc in efa_loadings.columns and zc in ae_weights.columns:
                mat[i, j] = tuckers_congruence(
                    efa_loadings[fc].values,
                    ae_weights[zc].values,
                )

    df = pd.DataFrame(mat, index=efa_cols, columns=ae_cols)
    log.info("TCC matrix (EFA rows × AE cols):\n" + df.round(4).to_string())
    return df


def compute_aligned_congruences(
    efa_aligned: pd.DataFrame,
    ae_aligned: pd.DataFrame,
    n_dims: int,
) -> pd.DataFrame:
    """TCC for each matched dimension pair after alignment."""
    rows = []
    for i in range(n_dims):
        fc = f"F{i+1}"
        zc = f"Z{i+1}"
        if fc in efa_aligned.columns and zc in ae_aligned.columns:
            phi = tuckers_congruence(efa_aligned[fc].values, ae_aligned[zc].values)
            if phi >= 0.95:
                interp = "equivalent"
            elif phi >= 0.85:
                interp = "fair similarity"
            else:
                interp = "poor similarity"
            rows.append({
                "efa_dim":        fc,
                "ae_dim":         zc,
                "tcc":            round(phi, 4),
                "interpretation": interp,
            })
    df = pd.DataFrame(rows)
    log.info("Aligned TCC values:\n" + df.to_string(index=False))
    return df


def run_comparison(
    efa_loadings: pd.DataFrame,
    ae_weights: pd.DataFrame,
    n_dims: int,
    efa_factor_scores: pd.DataFrame | None = None,
    ae_latent: pd.DataFrame | None = None,
    save: bool = True,
) -> dict:
    """Run the full structural comparison and return all results."""
    log.info(f"=== Starting structural comparison (k={n_dims}) ===")

    efa_aligned, ae_aligned = align_dimensions(efa_loadings, ae_weights)

    plot_side_by_side_heatmaps(efa_aligned, ae_aligned, n_dims, save=save)

    item_corr_df = compute_dimension_correlations(efa_aligned, ae_aligned, n_dims)
    plot_dimension_correlations(item_corr_df, n_dims, save=save)

    plot_item_scatter_per_dim(efa_aligned, ae_aligned, n_dims, save=save)

    tcc_matrix  = compute_congruence_matrix(efa_aligned, ae_aligned, n_dims)
    tcc_aligned = compute_aligned_congruences(efa_aligned, ae_aligned, n_dims)

    participant_corr_df = None
    if efa_factor_scores is not None and ae_latent is not None:
        ae_latent_aligned   = apply_alignment_to_latent(ae_latent, ae_weights, ae_aligned)
        participant_corr_df = compute_participant_correlations(
            efa_factor_scores, ae_latent_aligned, n_dims,
        )
        plot_participant_scatter(
            efa_factor_scores, ae_latent_aligned, participant_corr_df, n_dims, save=save,
        )
        if save:
            participant_corr_df.to_csv(
                OUTPUTS_TABLES / f"comparison_participant_correlations_k{n_dims}.csv",
                index=False,
            )
            ae_latent_aligned.to_csv(
                OUTPUTS_TABLES / f"ae_latent_aligned_k{n_dims}.csv",
            )

    if save:
        item_corr_df.to_csv(OUTPUTS_TABLES / f"comparison_dimension_correlations_k{n_dims}.csv", index=False)
        ae_aligned.to_csv(OUTPUTS_TABLES / f"ae_encoder_weights_aligned_k{n_dims}.csv")
        tcc_matrix.to_csv(OUTPUTS_TABLES / f"tcc_matrix_k{n_dims}.csv")
        tcc_aligned.to_csv(OUTPUTS_TABLES / f"tcc_aligned_k{n_dims}.csv", index=False)

    log.info("=== Structural comparison complete ===")
    return {
        "efa_aligned":          efa_aligned,
        "ae_aligned":           ae_aligned,
        "item_corr_df":         item_corr_df,
        "participant_corr_df":  participant_corr_df,
        "tcc_matrix":           tcc_matrix,
        "tcc_aligned":          tcc_aligned,
    }
