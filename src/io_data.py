import os
import pandas as pd
import numpy as np
import src.config as cfg

def _validate(df: pd.DataFrame, required: list, name: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"[{name}] Missing columns: {missing}")

def load_real(sort_after: bool = True) -> pd.DataFrame:
    """
    Load the real dataset.

    IMPORTANT:
    - If you use a *row-aligned* strict mask (mask rows correspond to the CSV row order),
      call load_real(sort_after=False), apply_strict_mask(...), and only then sort.

    Parameters
    ----------
    sort_after : bool
        If True (default), sort by DATE_COL and reset index.
        If False, preserve file order to keep alignment with row-based masks.
    """
    if not os.path.exists(cfg.REAL_DATA_PATH):
        raise FileNotFoundError(f"Missing real data: {cfg.REAL_DATA_PATH}")

    df = pd.read_csv(cfg.REAL_DATA_PATH)
    _validate(df, [cfg.DATE_COL, cfg.COUNTRY_COL, cfg.LABEL_COL] + cfg.FEATURE_COLS, "REAL")

    # Parse dates
    df[cfg.DATE_COL] = pd.to_datetime(df[cfg.DATE_COL], errors="coerce")
    if df[cfg.DATE_COL].isna().any():
        raise ValueError("Unparseable dates in DATE_COL.")

    # Parse numeric features
    for c in cfg.FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Parse label
    df[cfg.LABEL_COL] = pd.to_numeric(df[cfg.LABEL_COL], errors="coerce").fillna(0).astype(int)

    # Drop rows with missing required fields
    df = df.dropna(subset=cfg.FEATURE_COLS + [cfg.DATE_COL, cfg.COUNTRY_COL, cfg.LABEL_COL])

    # CRITICAL: do not sort here if you will apply a row-aligned mask
    if sort_after:
        df = df.sort_values(cfg.DATE_COL).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    return df

def load_mask() -> pd.DataFrame:
    """
    Load strict mask (expected to be row-aligned with the real CSV if used with apply_strict_mask).

    Mask must contain cfg.FEATURE_COLS with 0/1 values.
    """
    if not os.path.exists(cfg.MASK_PATH):
        raise FileNotFoundError(f"Missing mask: {cfg.MASK_PATH}")

    m = pd.read_csv(cfg.MASK_PATH)
    _validate(m, cfg.FEATURE_COLS, "MASK")

    for c in cfg.FEATURE_COLS:
        m[c] = pd.to_numeric(m[c], errors="coerce").fillna(0).astype(int)

    return m.reset_index(drop=True)

def apply_strict_mask(df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """
    Apply a strict row-aligned mask: keep only rows where ALL feature masks == 1.

    WARNING:
    - This assumes df and mask have identical row ordering.
    - If load_real() sorted by date before this step, alignment will be broken.
      Use load_real(sort_after=False) when STRICT_MASK_FILTER is enabled.
    """
    if len(df) != len(mask):
        raise ValueError(
            f"Row mismatch real({len(df)}) vs mask({len(mask)}). "
            f"This mask must align row-by-row with the real CSV."
        )

    # Keep rows where all feature masks are 1
    valid = (mask[cfg.FEATURE_COLS] == 1).all(axis=1)
    out = df.loc[valid].copy().reset_index(drop=True)
    return out

def load_synth(path: str, name: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing synth for {name}: {path}")

    df = pd.read_csv(path)
    _validate(df, [cfg.COUNTRY_COL, cfg.LABEL_COL] + cfg.FEATURE_COLS, f"SYNTH:{name}")

    for c in cfg.FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df[cfg.LABEL_COL] = pd.to_numeric(df[cfg.LABEL_COL], errors="coerce").fillna(0).astype(int)
    df = df.dropna(subset=cfg.FEATURE_COLS + [cfg.COUNTRY_COL, cfg.LABEL_COL]).reset_index(drop=True)
    return df
