import os
import re
import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score, f1_score
import src.config as cfg


# ------------------------------------------------------------
# Helper: parse split tag from prediction filename if needed
# ------------------------------------------------------------
def _parse_split_tag_from_pred_path(pred_test_path: str) -> str:
    """
    Expected filename style:
      HOLDOUT_USA__test__METHOD__CLF.csv
      TEMPORAL__test__METHOD__CLF.csv
    """
    base = os.path.basename(str(pred_test_path)).strip()
    base = re.sub(r"\.csv$", "", base)

    parts = base.split("__")
    if len(parts) >= 4 and parts[0]:
        return parts[0]
    return "UNKNOWN"


# ------------------------------------------------------------
# Calibration: Expected Calibration Error (ECE)
# ------------------------------------------------------------
def ece_score(y_true, probs, n_bins=15):
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)

        if not np.any(mask):
            continue

        conf = float(np.mean(probs[mask]))
        acc = float(np.mean(y_true[mask]))
        ece += (np.sum(mask) / n) * abs(acc - conf)

    return float(ece)


# ------------------------------------------------------------
# Cluster bootstrap by country (CORRECT)
# ------------------------------------------------------------
def cluster_bootstrap_metrics(
    df_pred,
    label_col,
    prob_col,
    country_col,
    threshold=0.5,
    n_boot=1000,
    seed=42,
    n_bins_ece=15,
):
    """
    Cluster bootstrap by country.
    Each bootstrap draw samples countries WITH replacement
    and includes all their rows.
    """
    rng = np.random.default_rng(seed)
    countries = df_pred[country_col].dropna().unique()

    pr_list, f1_list, ece_list = [], [], []

    draws = 0
    attempts = 0
    max_attempts = n_boot * 5

    while draws < n_boot and attempts < max_attempts:
        sampled = rng.choice(countries, size=len(countries), replace=True)

        boot_df = pd.concat(
            [df_pred[df_pred[country_col] == c] for c in sampled],
            ignore_index=True,
        )

        yb = boot_df[label_col].values
        pb = boot_df[prob_col].values
        attempts += 1

        if len(np.unique(yb)) < 2:
            continue

        pr = average_precision_score(yb, pb)
        yh = (pb >= threshold).astype(int)
        f1 = f1_score(yb, yh, zero_division=0)
        ece = ece_score(yb, pb, n_bins=n_bins_ece)

        pr_list.append(pr)
        f1_list.append(f1)
        ece_list.append(ece)
        draws += 1

    def summarize(arr):
        arr = np.asarray(arr, dtype=float)
        if len(arr) == 0:
            return {
                "mean": np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "n_effective": 0,
            }
        return {
            "mean": float(np.mean(arr)),
            "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)),
            "n_effective": int(len(arr)),
        }

    return {
        "pr_auc": summarize(pr_list),
        "f1": summarize(f1_list),
        "ece": summarize(ece_list),
    }


# ------------------------------------------------------------
# Run CI for each row in results_table.csv
# ------------------------------------------------------------
def run_bootstrap_for_run(
    run_dir,
    label_col="recession_label",
    prob_col="prob_recession",
    n_boot=1000,
    seed=42,
    default_threshold=0.5,
):
    results_path = os.path.join(run_dir, "results_table.csv")
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Missing: {results_path}")

    res = pd.read_csv(results_path)
    out_rows = []

    for _, row in res.iterrows():
        pred_path = row.get("pred_test_path", None)
        if not isinstance(pred_path, str) or not os.path.exists(pred_path):
            continue

        pred = pd.read_csv(pred_path)
        if label_col not in pred.columns or prob_col not in pred.columns:
            continue

        thr = row.get("best_threshold", default_threshold)
        try:
            thr = float(thr)
        except Exception:
            thr = float(default_threshold)

        stats = cluster_bootstrap_metrics(
            df_pred=pred,
            label_col=label_col,
            prob_col=prob_col,
            country_col=cfg.COUNTRY_COL,
            threshold=thr,
            n_boot=n_boot,
            seed=seed,
        )

        split_tag = row.get("split", None)
        if not isinstance(split_tag, str) or not split_tag.strip():
            split_tag = _parse_split_tag_from_pred_path(pred_path)

        out_rows.append(
            {
                "method": row.get("method"),
                "classifier": row.get("classifier"),
                "split_tag": split_tag,
                "best_threshold": thr,
                "pr_auc_mean": stats["pr_auc"]["mean"],
                "pr_auc_ci_low": stats["pr_auc"]["ci_low"],
                "pr_auc_ci_high": stats["pr_auc"]["ci_high"],
                "f1_mean": stats["f1"]["mean"],
                "f1_ci_low": stats["f1"]["ci_low"],
                "f1_ci_high": stats["f1"]["ci_high"],
                "ece_mean": stats["ece"]["mean"],
                "ece_ci_low": stats["ece"]["ci_low"],
                "ece_ci_high": stats["ece"]["ci_high"],
                "n_effective": stats["pr_auc"]["n_effective"],
                "pred_test_path": pred_path,
            }
        )

    out_df = pd.DataFrame(out_rows)
    out_path = os.path.join(run_dir, "bootstrap_ci.csv")
    out_df.to_csv(out_path, index=False)

    return out_path, out_df
