# Thesis Pipeline: EFA vs Autoencoder

**Structural Sensitivity of Mental Health Questionnaire Data to Linear and Non-Linear Representation Methods**

Bachelor thesis, Cognitive Science and Artificial Intelligence

---

**RQ**: To what extent do Exploratory Factor Analysis and a shallow autoencoder produce structurally equivalent representations of mental health questionnaire data? 

This is examined at three levels through four sub-questions:
**Sub-RQ 1**: Do the two methods identify similar item-level structural patterns across questionnaire items? 
**Sub-RQ 2**: Do the two methods place participants in similar relative positions in their respective representation spaces? 
**Sub-RQ 3a**: How stable is each method’s cluster structure under repeated subsampling? 
**Sub-RQ 3b**: To what extent do the cluster assignments from the two methods agree with each other?


---

## Dataset

Syeed et al. (2024), university students in Bangladesh. N = 2,022 participants after removing 6 fully identical duplicate rows. 26 items from three scales:

- PSS-10 (PSS1-PSS10): perceived stress
- GAD-7 (GAD1-GAD7): generalised anxiety
- PHQ-9 (PHQ1-PHQ9): depression

Source file: `Dataset/Processed.csv`

---

## Setup

```bash
pip install -r requirements.txt
```

**Note:** `scikit-learn` must be `<1.6` due to a `factor_analyzer` compatibility constraint. This is pinned in `requirements.txt`.

---

## Running the pipeline

Run the notebooks in order in VS Code:

1. `notebooks/01_eda.ipynb` - data validation and exploration
2. `notebooks/02_factor_analysis.ipynb` - parallel analysis and EFA
3. `notebooks/03_autoencoder.ipynb` - autoencoder training, takes around 5-10 minutes
4. `notebooks/04_comparison.ipynb` - structural comparison EFA vs AE
5. `notebooks/05_clustering.ipynb` - K-means clustering on both spaces
6. `notebooks/06_stability.ipynb` - stability analysis, takes around 10-20 minutes

Or from the terminal:

```bash
python run_pipeline.py              # run all notebooks
python run_pipeline.py --from 4     # re-run from notebook 4 onwards
python run_pipeline.py --from 3 --to 3  # re-run only notebook 3
```

---

## Source modules

All core analysis functions are in `src/`. The notebooks import from these.

- `config.py`: paths, item names, and all hyperparameters in one place
- `data_loader.py`: loads and validates the raw dataset
- `preprocessing.py`: reverse-scores PSS items 5-8, handles missing data, z-scores
- `factor_analysis_model.py`: parallel analysis and EFA fitting
- `autoencoder_model.py`: autoencoder architecture, training loop, latent extraction
- `comparison.py`: dimension alignment, heatmaps, TCC, Spearman correlations
- `clustering.py`: silhouette sweep and K-means on both representation spaces
- `evaluation.py`: stability analysis across 30 subsamples under three conditions

---

## Key methodological decisions

**EFA over PCA:** EFA models shared latent variance and separates it from item-specific error, which is appropriate for psychometric construct comparison. PCA decomposes total variance including error.

**Parallel analysis for factor count:** Compares real eigenvalues to eigenvalues from 1,000 random permutations. Factors are retained only when the real eigenvalue exceeds the 95th percentile of the random distribution.

**Oblimin rotation:** Anxiety, depression, and stress are correlated constructs, so oblique rotation is more appropriate than enforcing orthogonality.

**PSS reverse-scoring:** PSS items 5, 6, 7, 8 are positively worded and are reverse-scored before analysis so all items point in the same direction. This is applied in `preprocessing.py`, not in the source CSV.

**Autoencoder bottleneck size:** Evaluated independently at k = 2, 3, 4, 5, 6 using reconstruction error. Not inherited from the EFA solution.

**30 runs per bottleneck size:** Needed to separate training noise from data-driven instability. Mean and variance of MSE are reported across runs.

**No train/test split:** EFA is an exploratory method applied to the full dataset. The autoencoder is also run on the full dataset for a fair comparison.

**Three-condition stability design:** EFA is deterministic so its ARI variation reflects data variability only. The autoencoder is run with a fixed seed (data variability only) and a varying seed (data plus training variability) so the two sources of instability can be separated.

---

## Notes on academic integrity

- Composite scale scores are never used as model inputs. All analysis is on the 26 individual item responses.
- Encoder weights are described as item contribution patterns, not factor loadings.
- Cluster labels are structural groupings in learned representation spaces, not diagnostic categories.
- All preprocessing decisions are logged to `outputs/logs/`.
