import os
import re
import importlib.util
import numpy as np
import pandas as pd


def _find_class_in_repo(repo_root: str, keyword: str):
    """
    Find a Python class whose name contains keyword (case-insensitive)
    somewhere under repo_root, load it, and return the class object.
    """
    pat = re.compile(rf"class\s+(\w*{re.escape(keyword)}\w*)\b", re.IGNORECASE)

    for root, _, files in os.walk(repo_root):
        for f in files:
            if not f.endswith(".py"):
                continue
            path = os.path.join(root, f)

            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                    txt = fh.read()
            except Exception:
                continue

            m = pat.search(txt)
            if not m:
                continue

            class_name = m.group(1)
            spec = importlib.util.spec_from_file_location("artsyn_dynmod", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            if hasattr(mod, class_name):
                return getattr(mod, class_name)

    raise ImportError(f"Could not find a class matching keyword='{keyword}' under {repo_root}")


def _instantiate_generator(GenClass, epochs: int, seed: int):
    """
    Try to instantiate with common constructor signatures.
    """
    # Try common kwargs first
    for kwargs in (
        {"epochs": int(epochs), "random_state": int(seed)},
        {"epochs": int(epochs), "seed": int(seed)},
        {"epochs": int(epochs)},
        {},
    ):
        try:
            return GenClass(**kwargs)
        except Exception:
            continue

    # Fallback: try positional epochs
    try:
        return GenClass(int(epochs))
    except Exception as e:
        raise TypeError(f"Could not instantiate generator {GenClass}: {e}")
def _save_synth(run_dir, split_tag, gen, synth_df):
    outdir = os.path.join(run_dir, "synth")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{split_tag}__{gen}.csv")
    synth_df.to_csv(path, index=False)
    return path


def _fit_generator(gen, X: np.ndarray, y: np.ndarray):
    """
    Try common fit() signatures.
    """
    # Try (X, y)
    try:
        return gen.fit(X, y)
    except TypeError:
        pass

    # Try (X, y, ...) not supported here; if it needs more, we fail loudly.
    raise TypeError(
        "Generator.fit signature not supported. Expected fit(X, y). "
        "If your ARTSyn class needs different args, we must adapt this wrapper."
    )


def _sample_generator(gen, n_samples: int):
    """
    Try common sample() signatures.
    """
    for args, kwargs in (
        ((int(n_samples),), {}),
        ((), {"n_samples": int(n_samples)}),
        ((), {"n": int(n_samples)}),
    ):
        try:
            out = gen.sample(*args, **kwargs)
            return out
        except TypeError:
            continue

    raise TypeError("Generator.sample signature not supported. Expected sample(n) / sample(n_samples=...)")


def fit_and_generate_sbgan_or_ctdgan(
    train_df: pd.DataFrame,
    feature_cols: list,
    label_col: str,
    country_col: str,
    n_samples: int,
    seed: int,
    epochs: int,
    repo_root: str,
    keyword: str,  # "sbGAN" or "ctdGAN"
) -> pd.DataFrame:
    """
    Fit SB-GAN / ctdGAN on TRAIN ONLY and generate synthetic samples.

    Returns DataFrame with columns:
      feature_cols + [label_col, country_col]

    If the generator returns only X (features), we attach (label,country) by
    sampling the joint (label,country) pairs from train_df with replacement.
    """
    # Clean training inputs
    df = train_df[feature_cols + [label_col, country_col]].copy()
    for c in feature_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[label_col] = pd.to_numeric(df[label_col], errors="coerce").fillna(0).astype(int)
    df[country_col] = df[country_col].astype(str)
    df = df.dropna(subset=feature_cols + [label_col, country_col]).reset_index(drop=True)

    if len(df) < 20:
        raise ValueError("Too few training rows to fit the GAN reliably.")

    GenClass = _find_class_in_repo(repo_root, keyword)
    gen = _instantiate_generator(GenClass, epochs=epochs, seed=seed)

    X = df[feature_cols].to_numpy(float)
    y = df[label_col].to_numpy(int)

    _fit_generator(gen, X, y)

    Xs = _sample_generator(gen, n_samples=int(n_samples))

    # Some libs return DataFrame already; normalize to ndarray
    if isinstance(Xs, pd.DataFrame):
        Xs = Xs.to_numpy()

    Xs = np.asarray(Xs)
    if Xs.ndim != 2 or Xs.shape[1] != len(feature_cols):
        raise ValueError(
            f"Generator returned shape {Xs.shape}, expected (n_samples, {len(feature_cols)})"
        )

    synth_df = pd.DataFrame(Xs, columns=feature_cols)

    # Attach label+country by sampling JOINT distribution from training
    meta = df[[label_col, country_col]].sample(
        n=len(synth_df),
        replace=True,
        random_state=int(seed),
    ).reset_index(drop=True)

    synth_df[label_col] = meta[label_col].astype(int).values
    synth_df[country_col] = meta[country_col].astype(str).values

    return synth_df.reset_index(drop=True)
