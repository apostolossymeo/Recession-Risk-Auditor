import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

def time_train_val_split(df, date_col, val_ratio=0.15):
    """
    Time-based split inside TRAIN to tune threshold without leakage.
    Uses earliest (1-val_ratio) for fit, latest val_ratio for validation.
    """
    df = df.sort_values(date_col).reset_index(drop=True)
    n = len(df)
    n_val = max(1, int(n * val_ratio))
    fit_df = df.iloc[: n - n_val].copy()
    val_df = df.iloc[n - n_val :].copy()
    return fit_df, val_df

def sweep_best_threshold(y_true, probs, grid=None):
    """
    Finds threshold that maximizes F1 on validation.

    IMPORTANT for rare events:
    probabilities can be extremely small (< 0.01), so we must search below 0.01.
    """
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)

    if grid is None:
        # very low region (log-spaced) + normal region (linear)
        grid = np.unique(np.concatenate([
            np.logspace(-6, -2, 30),         # 1e-6 ... 1e-2
            np.linspace(0.01, 0.20, 40),
            np.linspace(0.20, 0.60, 41),
            np.linspace(0.60, 0.95, 8),
        ]))

    best = {"threshold": 0.5, "f1": -1.0, "precision": 0.0, "recall": 0.0}
    for t in grid:
        y_hat = (probs >= t).astype(int)
        f1 = f1_score(y_true, y_hat, zero_division=0)
        if f1 > best["f1"]:
            best = {
                "threshold": float(t),
                "f1": float(f1),
                "precision": float(precision_score(y_true, y_hat, zero_division=0)),
                "recall": float(recall_score(y_true, y_hat, zero_division=0)),
            }
    return best
