import numpy as np
import src.config as cfg
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE

def _xy(df):
    X = df[cfg.FEATURE_COLS].to_numpy(dtype=float)
    y = df[cfg.LABEL_COL].to_numpy(dtype=int)
    return X, y

def real_only(train_df):
    return _xy(train_df)

def smote(train_df):
    X, y = _xy(train_df)
    return SMOTE(random_state=cfg.SEED).fit_resample(X, y)

def adasyn(train_df):
    X, y = _xy(train_df)
    return ADASYN(random_state=cfg.SEED).fit_resample(X, y)

def borderline_smote(train_df):
    X, y = _xy(train_df)
    return BorderlineSMOTE(random_state=cfg.SEED).fit_resample(X, y)
