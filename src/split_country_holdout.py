import pandas as pd
import src.config as cfg


def country_holdout_split(df, holdout_country):
    """
    Train: all countries except holdout_country, within TRAIN window.
    Test: holdout_country within TEST window (labeled).
    Blackout: holdout_country after TEST_END (unlabeled).
    """

    # --------------------------------------------------
    # HARD GUARD: fail fast if country label is wrong
    # --------------------------------------------------
    available = set(df[cfg.COUNTRY_COL].dropna().unique())
    if holdout_country not in available:
        raise ValueError(
            f"Holdout country '{holdout_country}' not found in data labels. "
            f"Available: {sorted(available)}"
        )

    # Ensure deterministic ordering
    df = df.sort_values(cfg.DATE_COL).copy()

    train = df[
        (df[cfg.DATE_COL] <= cfg.TRAIN_END) &
        (df[cfg.COUNTRY_COL] != holdout_country)
    ].copy()

    test = df[
        (df[cfg.DATE_COL] > cfg.TRAIN_END) &
        (df[cfg.DATE_COL] <= cfg.TEST_END) &
        (df[cfg.COUNTRY_COL] == holdout_country)
    ].copy()

    blackout = df[
        (df[cfg.DATE_COL] > cfg.TEST_END) &
        (df[cfg.COUNTRY_COL] == holdout_country)
    ].copy()

    return train, test, blackout
