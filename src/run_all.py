import os
import pandas as pd
import numpy as np
import joblib

import src.config as cfg
from src.registry import new_run_id, init_run_dir, save_json
from src.logger import Logger
from src.io_data import load_real, load_mask, apply_strict_mask
from src.split_time import temporal_split
from src.split_country_holdout import country_holdout_split

from src.metrics import classification_metrics
from src.audit_core import fidelity_metrics, subspace_purity, stability_metrics
from src.audit_adv import manifold_precision_recall
from src.stress_tests import run_stress_tests
from src.threshold_tuning import time_train_val_split, sweep_best_threshold

from src.models import make_model
from src.synth_factory import generate_synth_from_train

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE

from src.plots import (
    plot_risk_timeseries,
    plot_pr_curve,
    plot_roc_curve,
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_method_comparison_bar,
    plot_heatmap_split_method,
    plot_pca_manifold,
)

from src.bootstrap_ci import run_bootstrap_for_run


def _ensure_dirs(run_dir=None):
    os.makedirs(cfg.REPORT_DIR, exist_ok=True)
    os.makedirs(cfg.RUNS_DIR, exist_ok=True)
    if run_dir is not None:
        os.makedirs(os.path.join(run_dir, "predictions"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "synth"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "tables"), exist_ok=True)


def _save_pred(run_dir, tag, df_part, probs, include_y=True):
    out = df_part[[cfg.DATE_COL, cfg.COUNTRY_COL]].copy()
    if include_y and cfg.LABEL_COL in df_part.columns:
        out[cfg.LABEL_COL] = df_part[cfg.LABEL_COL].values
    out["prob_recession"] = probs
    path = os.path.join(run_dir, "predictions", f"{tag}.csv")
    out.to_csv(path, index=False)
    return path


def _save_model(run_dir, split_tag, method_name, clf_name, model_obj):
    path = os.path.join(run_dir, "models", f"{split_tag}__{method_name}__{clf_name}.joblib")
    joblib.dump(model_obj, path)
    return path


def _save_synth(run_dir, split_tag, gen_name, synth_df, suffix=""):
    name = f"{split_tag}__{gen_name}{suffix}.csv"
    path = os.path.join(run_dir, "synth", name)
    synth_df.to_csv(path, index=False)
    return path


def _make_baseline_pipeline(method_name: str, clf_name: str):
    model = make_model(clf_name)

    needs_scaling = (clf_name.upper() == "LOGREG") or (method_name in {"SMOTE", "ADASYN", "BORDERLINE_SMOTE"})
    steps = []
    if needs_scaling:
        steps.append(("scaler", StandardScaler()))

    if method_name == "REAL_ONLY":
        pass
    elif method_name == "SMOTE":
        steps.append(("resample", SMOTE(random_state=cfg.SEED)))
    elif method_name == "ADASYN":
        steps.append(("resample", ADASYN(random_state=cfg.SEED)))
    elif method_name == "BORDERLINE_SMOTE":
        steps.append(("resample", BorderlineSMOTE(random_state=cfg.SEED)))
    else:
        raise ValueError(f"Unknown baseline method: {method_name}")

    steps.append(("model", model))
    return ImbPipeline(steps)


def _make_model_pipeline_for_gan(clf_name: str):
    model = make_model(clf_name)
    if clf_name.upper() == "LOGREG":
        return SkPipeline([("scaler", StandardScaler()), ("model", model)])
    return SkPipeline([("model", model)])


def _run_one(
    run_dir,
    log,
    split_tag,
    method_name,
    clf_name,
    train_df,
    test_df,
    blackout_df,
    fit_df,
    val_df,
    synth_df=None,
    synth_fit_df=None,
):
    # Keep deterministic ordering for stability metrics
    test_df = test_df.sort_values(cfg.DATE_COL).reset_index(drop=True)
    blackout_df = blackout_df.sort_values(cfg.DATE_COL).reset_index(drop=True)
    fit_df = fit_df.sort_values(cfg.DATE_COL).reset_index(drop=True)
    val_df = val_df.sort_values(cfg.DATE_COL).reset_index(drop=True)

    if method_name in cfg.RESAMPLERS:
        # -------------------------------
        # Baselines: tune threshold on FIT->VAL
        # -------------------------------
        pipe = _make_baseline_pipeline(method_name, clf_name)
        pipe.fit(fit_df[cfg.FEATURE_COLS], fit_df[cfg.LABEL_COL])

        val_probs = pipe.predict_proba(val_df[cfg.FEATURE_COLS])[:, 1]
        thr_info = sweep_best_threshold(val_df[cfg.LABEL_COL].values, val_probs)
        best_thr = float(thr_info["threshold"])

        # Final train on FULL TRAIN
        pipe = _make_baseline_pipeline(method_name, clf_name)
        pipe.fit(train_df[cfg.FEATURE_COLS], train_df[cfg.LABEL_COL])

        model_path = _save_model(run_dir, split_tag, method_name, clf_name, pipe)

        # Predict
        test_probs = pipe.predict_proba(test_df[cfg.FEATURE_COLS])[:, 1]
        pred_test_path = _save_pred(
            run_dir,
            f"{split_tag}__test__{method_name}__{clf_name}",
            test_df,
            test_probs,
            include_y=True,
        )

        if len(blackout_df):
            blk_probs = pipe.predict_proba(blackout_df[cfg.FEATURE_COLS])[:, 1]
            pred_blk_path = _save_pred(
                run_dir,
                f"{split_tag}__blackout__{method_name}__{clf_name}",
                blackout_df,
                blk_probs,
                include_y=False,
            )
        else:
            pred_blk_path = None

        # Metrics
        y_true = test_df[cfg.LABEL_COL].values
        m = classification_metrics(y_true, test_probs, threshold=best_thr)

        m["best_threshold"] = best_thr
        m["val_f1_at_best_threshold"] = float(thr_info["f1"])
        m["val_precision_at_best_threshold"] = float(thr_info["precision"])
        m["val_recall_at_best_threshold"] = float(thr_info["recall"])

        # Audits (baseline vs real manifold)
        X_real = train_df[cfg.FEATURE_COLS].to_numpy(float)
        audit_Xsyn = X_real
        audit_countries = train_df[cfg.COUNTRY_COL].values

        aud = {}
        aud.update(fidelity_metrics(X_real, audit_Xsyn))
        aud.update(subspace_purity(audit_Xsyn, audit_countries))
        aud.update(stability_metrics(test_probs))
        aud.update(manifold_precision_recall(X_real, audit_Xsyn))
        aud.update(run_stress_tests(X_real, audit_Xsyn))

        n_aug_train = int(len(train_df))

    else:
        # -------------------------------
        # GAN augmentation (NO GAN TRAINING HERE)
        # -------------------------------
        if synth_df is None or synth_fit_df is None:
            raise ValueError("synth_df and synth_fit_df are required for GAN methods")

        # Threshold tuning uses FIT + synth(FIT)
        aug_fit = pd.concat([fit_df, synth_fit_df], ignore_index=True)
        pipe = _make_model_pipeline_for_gan(clf_name)
        pipe.fit(aug_fit[cfg.FEATURE_COLS], aug_fit[cfg.LABEL_COL])

        val_probs = pipe.predict_proba(val_df[cfg.FEATURE_COLS])[:, 1]
        thr_info = sweep_best_threshold(val_df[cfg.LABEL_COL].values, val_probs)
        best_thr = float(thr_info["threshold"])

        # Final train uses FULL TRAIN + synth(FULL)
        aug_train = pd.concat([train_df, synth_df], ignore_index=True)

        pipe = _make_model_pipeline_for_gan(clf_name)
        pipe.fit(aug_train[cfg.FEATURE_COLS], aug_train[cfg.LABEL_COL])

        model_path = _save_model(run_dir, split_tag, method_name, clf_name, pipe)

        # Predict
        test_probs = pipe.predict_proba(test_df[cfg.FEATURE_COLS])[:, 1]
        pred_test_path = _save_pred(
            run_dir,
            f"{split_tag}__test__{method_name}__{clf_name}",
            test_df,
            test_probs,
            include_y=True,
        )

        if len(blackout_df):
            blk_probs = pipe.predict_proba(blackout_df[cfg.FEATURE_COLS])[:, 1]
            pred_blk_path = _save_pred(
                run_dir,
                f"{split_tag}__blackout__{method_name}__{clf_name}",
                blackout_df,
                blk_probs,
                include_y=False,
            )
        else:
            pred_blk_path = None

        # Metrics
        y_true = test_df[cfg.LABEL_COL].values
        m = classification_metrics(y_true, test_probs, threshold=best_thr)

        m["best_threshold"] = best_thr
        m["val_f1_at_best_threshold"] = float(thr_info["f1"])
        m["val_precision_at_best_threshold"] = float(thr_info["precision"])
        m["val_recall_at_best_threshold"] = float(thr_info["recall"])

        # Audits: real vs synthetic manifold
        X_real = train_df[cfg.FEATURE_COLS].to_numpy(float)
        audit_Xsyn = synth_df[cfg.FEATURE_COLS].to_numpy(float)
        audit_countries = synth_df[cfg.COUNTRY_COL].values

        aud = {}
        aud.update(fidelity_metrics(X_real, audit_Xsyn))
        aud.update(subspace_purity(audit_Xsyn, audit_countries))
        aud.update(stability_metrics(test_probs))
        aud.update(manifold_precision_recall(X_real, audit_Xsyn))
        aud.update(run_stress_tests(X_real, audit_Xsyn))

        n_aug_train = int(len(aug_train))

    rec = {
        "split": split_tag,
        "method": method_name,
        "classifier": clf_name,
        **m,
        **aud,
        "pred_test_path": pred_test_path,
        "pred_blackout_path": pred_blk_path,
        "model_path": model_path,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_blackout": int(len(blackout_df)),
        "n_aug_train": int(n_aug_train),
    }
    return rec


def main():
    run_id = new_run_id()
    run_dir = init_run_dir(run_id)
    _ensure_dirs(run_dir)

    log = Logger(run_dir)
    log.log(f"RUN START {run_id}")

    # Load real (+ mask) — correct mask alignment
    df = load_real(sort_after=False)
    mask = load_mask()
    df = apply_strict_mask(df, mask)
    df = df.sort_values(cfg.DATE_COL).reset_index(drop=True)

    # Save config snapshot
    save_json(
        run_dir,
        "config_snapshot.json",
        {
            "TRAIN_END": cfg.TRAIN_END,
            "TEST_END": cfg.TEST_END,
            "FEATURE_COLS": cfg.FEATURE_COLS,
            "RESAMPLERS": cfg.RESAMPLERS,
            "GEN_MODELS": cfg.GEN_MODELS,
            "CLASSIFIERS": cfg.CLASSIFIERS,
            "STRICT_MASK_FILTER": cfg.STRICT_MASK_FILTER,
            "STRESS_TESTS": cfg.STRESS_TESTS,
            "SEED": cfg.SEED,
            "COUNTRY_HOLDOUT_ENABLED": getattr(cfg, "COUNTRY_HOLDOUT_ENABLED", False),
            "HOLDOUT_COUNTRIES": getattr(cfg, "HOLDOUT_COUNTRIES", None),
            "GEN_EPOCHS": getattr(cfg, "GEN_EPOCHS", None),
            "SYNTH_N_SAMPLES": getattr(cfg, "SYNTH_N_SAMPLES", None),
        },
    )

    # Decide split mode
    if getattr(cfg, "COUNTRY_HOLDOUT_ENABLED", False):
        countries = getattr(cfg, "HOLDOUT_COUNTRIES", None)
        if not countries:
            countries = sorted(df[cfg.COUNTRY_COL].dropna().unique().tolist())
        holdout_runs = countries
    else:
        holdout_runs = [None]

    all_results = []

    for holdout in holdout_runs:
        if holdout is None:
            split_tag = "TEMPORAL"
            train_df, test_df, blackout_df = temporal_split(df)
        else:
            split_tag = f"HOLDOUT_{holdout}"
            train_df, test_df, blackout_df = country_holdout_split(df, holdout)

        if len(test_df) == 0:
            log.log(f"⚠️ {split_tag}: No TEST rows. Skipping.")
            continue

        log.log(f"=== SPLIT: {split_tag} | train={len(train_df)} test={len(test_df)} blackout={len(blackout_df)} ===")

        # Precompute FIT/VAL once per split (used everywhere)
        fit_df, val_df = time_train_val_split(train_df, cfg.DATE_COL, val_ratio=0.15)

        # Baselines
        for method in cfg.RESAMPLERS:
            for clf in cfg.CLASSIFIERS:
                log.log(f"Running {split_tag} :: {method} + {clf}")
                rec = _run_one(
                    run_dir,
                    log,
                    split_tag,
                    method,
                    clf,
                    train_df,
                    test_df,
                    blackout_df,
                    fit_df,
                    val_df,
                )
                all_results.append(rec)

        # GANs (ONLY 2 GAN trainings per split: FIT and FULL)
        for gen in cfg.GEN_MODELS:
            log.log(f"Generating synth for {split_tag} :: {gen} (FIT for tuning)")
            try:
                synth_fit_df = generate_synth_from_train(fit_df, gen)
                synth_fit_path = _save_synth(run_dir, split_tag, gen, synth_fit_df, suffix="__FIT")
                log.log(f"Saved synth FIT: {synth_fit_path}")
            except Exception as e:
                log.log(f"❌ Failed synth FIT generation for {split_tag} :: {gen}: {e}")
                continue

            log.log(f"Generating synth for {split_tag} :: {gen} (FULL for final training)")
            try:
                synth_full_df = generate_synth_from_train(train_df, gen)
                synth_full_path = _save_synth(run_dir, split_tag, gen, synth_full_df, suffix="__FULL")
                log.log(f"Saved synth FULL: {synth_full_path}")
            except Exception as e:
                log.log(f"❌ Failed synth FULL generation for {split_tag} :: {gen}: {e}")
                continue

            for clf in cfg.CLASSIFIERS:
                log.log(f"Running {split_tag} :: {gen} + {clf}")
                rec = _run_one(
                    run_dir,
                    log,
                    split_tag,
                    gen,
                    clf,
                    train_df,
                    test_df,
                    blackout_df,
                    fit_df,
                    val_df,
                    synth_df=synth_full_df,
                    synth_fit_df=synth_fit_df,
                )
                all_results.append(rec)

    # Save results tables
    df_res = pd.DataFrame(all_results)

    table_path = os.path.join(run_dir, "results_table.csv")
    df_res.to_csv(table_path, index=False)
    log.log(f"Saved results_table.csv: {table_path}")

    summary_cols = [c for c in df_res.columns if c not in ["pred_test_path", "pred_blackout_path", "model_path"]]
    summary_path = os.path.join(run_dir, "audit_summary.csv")
    df_res[summary_cols].to_csv(summary_path, index=False)
    log.log(f"Saved audit_summary.csv: {summary_path}")

    # Bootstrap CI (cluster bootstrap by country)
    try:
        ci_path, _ = run_bootstrap_for_run(run_dir, n_boot=1000, seed=cfg.SEED)
        log.log(f"Saved bootstrap CI: {ci_path}")
    except Exception as e:
        log.log(f"⚠️ Bootstrap CI failed: {e}")

    # -------------------------------
    # Thesis plots (7 clean figures)
    # -------------------------------
    plots_dir = os.path.join(run_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    if len(df_res) > 0 and "pr_auc" in df_res.columns:
        # Best overall by PR-AUC
        best = df_res.sort_values("pr_auc", ascending=False).head(1).iloc[0]
        pred_df = pd.read_csv(best["pred_test_path"])
        y_true = pred_df[cfg.LABEL_COL].values
        probs = pred_df["prob_recession"].values
        thr = float(best.get("best_threshold", 0.5))

        plot_risk_timeseries(
            pred_df,
            outpath=os.path.join(plots_dir, "fig1_risk_timeseries_best.png"),
            title=f"Mean Recession Risk Over Time (Best Model: {best['split']} | {best['method']} + {best['classifier']})",
        )

        plot_pr_curve(
            y_true,
            probs,
            outpath=os.path.join(plots_dir, "fig2_pr_curve_best.png"),
            title="Precision–Recall Curve (Best Model)",
        )

        plot_roc_curve(
            y_true,
            probs,
            outpath=os.path.join(plots_dir, "fig3_roc_curve_best.png"),
            title="ROC Curve (Best Model)",
        )

        plot_calibration_curve(
            y_true,
            probs,
            outpath=os.path.join(plots_dir, "fig4_calibration_best.png"),
            title="Calibration Curve (Best Model)",
            n_bins=10,
        )

        plot_confusion_matrix(
            y_true,
            probs,
            threshold=thr,
            outpath=os.path.join(plots_dir, "fig5_confusion_best.png"),
            title=f"Confusion Matrix at Tuned Threshold (Best Model, threshold={thr:.3f})",
        )

        plot_method_comparison_bar(
            df_res,
            metric="pr_auc",
            outpath=os.path.join(plots_dir, "fig6_method_comparison_pr_auc.png"),
            title="Method Comparison (PR-AUC; mean ± std across splits/classifiers)",
        )

        plot_heatmap_split_method(
            df_res,
            metric="pr_auc",
            outpath=os.path.join(plots_dir, "fig7_heatmap_split_method_pr_auc.png"),
            title="Best PR-AUC by Split and Method (max over classifiers)",
        )

        # Optional PCA manifold if best is GAN
        if best["method"] in cfg.GEN_MODELS:
            if best["split"] == "TEMPORAL":
                train_df_best, _, _ = temporal_split(df)
            else:
                hold_country = best["split"].replace("HOLDOUT_", "")
                train_df_best, _, _ = country_holdout_split(df, hold_country)

            X_real = train_df_best[cfg.FEATURE_COLS].to_numpy(float)

            synth_path_full = os.path.join(run_dir, "synth", f"{best['split']}__{best['method']}__FULL.csv")
            synth_path_plain = os.path.join(run_dir, "synth", f"{best['split']}__{best['method']}.csv")

            synth_path = synth_path_full if os.path.exists(synth_path_full) else synth_path_plain
            if os.path.exists(synth_path):
                synth_df_best = pd.read_csv(synth_path)
                X_syn = synth_df_best[cfg.FEATURE_COLS].to_numpy(float)
                plot_pca_manifold(
                    X_real,
                    X_syn,
                    outpath=os.path.join(plots_dir, "fig8_pca_manifold_best_gan.png"),
                    title=f"PCA Manifold: Real vs Synthetic ({best['method']}, {best['split']})",
                )

    log.log("RUN COMPLETE ✅")
    print("\n✅ DONE. Run folder:", run_dir)
    print("Key outputs:")
    print(" - results_table.csv")
    print(" - audit_summary.csv")
    print(" - bootstrap_ci.csv")
    print(" - models/ (all trained models)")
    print(" - synth/ (all synth datasets used)")
    print(" - plots/ (thesis figures)")


if __name__ == "__main__":
    main()
