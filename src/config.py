import os

# ----------------------------
# Project paths (Colab)
# ----------------------------
PROJECT_ROOT = "/content/recession_audit"
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
REPORT_DIR = os.path.join(PROJECT_ROOT, "reports")
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")

# Real data
REAL_DATA_PATH = os.path.join(DATA_DIR, "G7_Highly_Imbalanced_Data.csv")
MASK_PATH = os.path.join(DATA_DIR, "G7_Highly_Imbalanced_Mask.csv")

# ARTSyn repo location (cloned in /content)
ARTSYN_ROOT = "/content/recession_audit/ARTSyn"


# EXPORT DIRECTORY AND NOT CSV
SYNTH_DIR = os.path.join(DATA_DIR, "synth")

# ----------------------------
# Dataset schema
# ----------------------------
DATE_COL = "date"
COUNTRY_COL = "country"
LABEL_COL = "recession_label"
FEATURE_COLS = ["yield_spread", "stock_index", "oil_price", "industrial_prod"]

# ----------------------------
# Time splits (no leakage)
# ----------------------------
TRAIN_END = "2005-12-31"
TEST_END = "2022-12-31"

# ----------------------------
# Masking behavior
# ----------------------------
STRICT_MASK_FILTER = True

# ----------------------------
# Experiment matrix
# ----------------------------
RESAMPLERS = ["REAL_ONLY", "SMOTE", "ADASYN", "BORDERLINE_SMOTE"]

GEN_MODELS = ["SB-GAN", "ctdGAN"]

CLASSIFIERS = ["LOGREG", "RANDOM_FOREST", "GRADIENT_BOOSTING"]

# ----------------------------
# Audit settings
# ----------------------------
K_NEIGHBORS_PURITY = 10
PCA_COMPONENTS = 4
MANIFOLD_K = 5

# Stress tests (feature shocks)
STRESS_TESTS = [
    {"name": "shock_oil", "feature": "oil_price", "delta": 2.0},
    {"name": "shock_yield", "feature": "yield_spread", "delta": -1.0},
    {"name": "shock_stocks", "feature": "stock_index", "delta": -2.0},
]

# --- Country Holdout (Upgrade #2) ---
COUNTRY_HOLDOUT_ENABLED = True
HOLDOUT_COUNTRIES = ["USA","UK","Germany","Japan","Canada","France","Italy"]


# ----------------------------
# Reproducibility
# ----------------------------
SEED = 42

# Synthetic sample sizing (if ARTSyn wrapper supports it)
SYNTH_SAMPLES_PER_CLASS = None  # set int if you want fixed size

GEN_EPOCHS = 80
SYNTH_N_SAMPLES = None  # leave None to use len(train_df)
