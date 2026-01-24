import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve, roc_curve, confusion_matrix
from sklearn.calibration import calibration_curve

import src.config as cfg


def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def plot_risk_timeseries(df_pred: pd.DataFrame, outpath: str, title: str):
    """
    Mean predicted recession probability over time (averaged across countries).
    Expects columns: cfg.DATE_COL, cfg.COUNTRY_COL, prob_recession
    """
    _ensure_dir(outpath)
    df = df_pred.copy()
    df[cfg.DATE_COL] = pd.to_datetime(df[cfg.DATE_COL])
    df = df.sort_values(cfg.DATE_COL)

    mean_series = df.groupby(cfg.DATE_COL)["prob_recession"].mean()

    plt.figure(figsize=(12, 4.2))
    plt.plot(mean_series.index, mean_series.values, linewidth=2)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Mean predicted recession probability")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_pr_curve(y_true, probs, outpath: str, title: str):
    """Precision–Recall curve."""
    _ensure_dir(outpath)
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)

    precision, recall, _ = precision_recall_curve(y_true, probs)

    plt.figure(figsize=(6.2, 5.2))
    plt.plot(recall, precision, linewidth=2)
    plt.title(title)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_roc_curve(y_true, probs, outpath: str, title: str):
    """ROC curve."""
    _ensure_dir(outpath)
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)

    fpr, tpr, _ = roc_curve(y_true, probs)

    plt.figure(figsize=(6.2, 5.2))
    plt.plot(fpr, tpr, linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.title(title)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_calibration_curve(y_true, probs, outpath: str, title: str, n_bins: int = 10):
    """Reliability diagram (calibration curve)."""
    _ensure_dir(outpath)
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)

    frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=n_bins, strategy="uniform")

    plt.figure(figsize=(6.2, 5.2))
    plt.plot(mean_pred, frac_pos, marker="o", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.title(title)
    plt.xlabel("Mean predicted probability (bin)")
    plt.ylabel("Observed frequency")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_confusion_matrix(y_true, probs, threshold: float, outpath: str, title: str):
    """Confusion matrix at a chosen threshold."""
    _ensure_dir(outpath)
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)
    y_hat = (probs >= float(threshold)).astype(int)

    cm = confusion_matrix(y_true, y_hat, labels=[0, 1])

    plt.figure(figsize=(5.6, 5.0))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks([0, 1], ["No recession (0)", "Recession (1)"])
    plt.yticks([0, 1], ["No recession (0)", "Recession (1)"])

    # annotate counts
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(int(v)), ha="center", va="center", fontsize=12)

    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_method_comparison_bar(df_res: pd.DataFrame, metric: str, outpath: str, title: str):
    """
    Bar chart: mean metric per method across all splits/classifiers.
    """
    _ensure_dir(outpath)
    df = df_res.copy()
    df = df.dropna(subset=[metric, "method"])

    agg = df.groupby("method")[metric].agg(["mean", "std", "count"]).reset_index()
    agg = agg.sort_values("mean", ascending=False)

    x = np.arange(len(agg))
    means = agg["mean"].values
    stds = agg["std"].fillna(0.0).values

    plt.figure(figsize=(10.5, 4.8))
    plt.bar(x, means, yerr=stds, capsize=3)
    plt.title(title)
    plt.xlabel("Method")
    plt.ylabel(metric.replace("_", " ").upper())
    plt.xticks(x, agg["method"].values, rotation=25, ha="right")
    if metric in {"pr_auc", "roc_auc", "f1"}:
        plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_heatmap_split_method(df_res: pd.DataFrame, metric: str, outpath: str, title: str):
    """
    Heatmap: best (max) metric per split x method (aggregating over classifiers).
    """
    _ensure_dir(outpath)
    df = df_res.copy()
    df = df.dropna(subset=[metric, "split", "method"])

    # take max over classifiers per (split, method)
    pivot = df.pivot_table(index="split", columns="method", values=metric, aggfunc="max")

    # stable ordering
    pivot = pivot.sort_index()

    mat = pivot.values
    rows = pivot.index.tolist()
    cols = pivot.columns.tolist()

    plt.figure(figsize=(1.2 * max(6, len(cols)), 0.55 * max(6, len(rows))))
    plt.imshow(mat, aspect="auto", interpolation="nearest")
    plt.title(title)
    plt.xlabel("Method")
    plt.ylabel("Split")
    plt.xticks(np.arange(len(cols)), cols, rotation=25, ha="right")
    plt.yticks(np.arange(len(rows)), rows)

    # annotate values
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isfinite(val):
                plt.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_pca_manifold(real_X, synth_X, outpath: str, title: str):
    """2D PCA scatter: Real vs Synthetic."""
    _ensure_dir(outpath)

    pca = PCA(n_components=2, random_state=cfg.SEED)
    R = pca.fit_transform(real_X)
    S = pca.transform(synth_X)

    plt.figure(figsize=(6.2, 5.4))
    plt.scatter(R[:, 0], R[:, 1], alpha=0.25, s=10, label="Real")
    plt.scatter(S[:, 0], S[:, 1], alpha=0.25, s=10, label="Synthetic")
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()
