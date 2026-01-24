import os
import pandas as pd
import src.config as cfg

def temporal_split(df: pd.DataFrame):
    train = df[df[cfg.DATE_COL] <= cfg.TRAIN_END].copy()
    test = df[(df[cfg.DATE_COL] > cfg.TRAIN_END) & (df[cfg.DATE_COL] <= cfg.TEST_END)].copy()
    blackout = df[df[cfg.DATE_COL] > cfg.TEST_END].copy()
    return train, test, blackout

def save_splits(train, test, blackout):
    train_path = os.path.join(cfg.DATA_DIR, "real_train.csv")
    test_path = os.path.join(cfg.DATA_DIR, "real_test.csv")
    blk_path = os.path.join(cfg.DATA_DIR, "real_blackout.csv")
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    blackout.to_csv(blk_path, index=False)
    return {"train": train_path, "test": test_path, "blackout": blk_path}
