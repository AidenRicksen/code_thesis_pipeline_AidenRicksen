"""
Central configuration for the thesis pipeline.
All paths, item definitions, and analysis parameters live here.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW        = ROOT / "data" / "raw"
DATA_PROCESSED  = ROOT / "data" / "processed"
OUTPUTS_FIGURES = ROOT / "outputs" / "figures"
OUTPUTS_TABLES  = ROOT / "outputs" / "tables"
OUTPUTS_LOGS    = ROOT / "outputs" / "logs"
MODELS_DIR      = ROOT / "models"

DATASET_SOURCE  = ROOT / "Dataset" / "Processed.csv"
ITEMS_FILE      = DATA_PROCESSED / "items_cleaned.csv"
ITEMS_SCALED    = DATA_PROCESSED / "items_scaled.csv"

# Item definitions — order: PSS-10, GAD-7, PHQ-9
PSS_ITEMS = [f"PSS{i}" for i in range(1, 11)]
GAD_ITEMS = [f"GAD{i}" for i in range(1, 8)]
PHQ_ITEMS = [f"PHQ{i}" for i in range(1, 10)]

ALL_ITEMS = PSS_ITEMS + GAD_ITEMS + PHQ_ITEMS

SCALE_MEMBERSHIP = (
    {item: "PSS" for item in PSS_ITEMS}
    | {item: "GAD" for item in GAD_ITEMS}
    | {item: "PHQ" for item in PHQ_ITEMS}
)

# PSS5-PSS8 are positively worded (higher = less stress), so they need
# to be reverse-scored before analysis. Formula: reversed = MAX - original.
PSS_REVERSE_ITEMS = ["PSS5", "PSS6", "PSS7", "PSS8"]
PSS_ITEM_MAX      = 4

# EFA settings
EFA_ROTATION    = "oblimin"  # oblique because anxiety, depression, stress are correlated
EFA_N_ITERS_PA  = 1000
EFA_RANDOM_SEED = 42

# Autoencoder settings
AE_BOTTLENECK_SIZES = [2, 3, 4, 5, 6]
AE_HIDDEN_DIM       = 16
AE_EPOCHS           = 200
AE_LEARNING_RATE    = 1e-3
AE_BATCH_SIZE       = 64
AE_N_RUNS           = 30   # seeds 0 through 29
AE_BASE_SEED        = 0

# Clustering settings
CLUSTER_K_RANGE = range(2, 8)
CLUSTER_N_INIT  = 20

# Stability settings
STABILITY_N_ITER      = 30
STABILITY_SUBSAMPLE   = 0.80
STABILITY_RANDOM_SEED = 99

# Visualization
FIGURE_DPI    = 150
FIGURE_FORMAT = "png"
