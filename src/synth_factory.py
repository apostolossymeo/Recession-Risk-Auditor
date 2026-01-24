import os
import pandas as pd
import src.config as cfg

from src.generators.artsyn_gans import fit_and_generate_sbgan_or_ctdgan


def _resolve_repo_root() -> str:
    # prefer cfg.ARTSYN_ROOT if it exists; otherwise try common fallbacks
    cand = str(getattr(cfg, "ARTSYN_ROOT", "")).strip()
    if cand and os.path.exists(cand):
        return cand

    fallbacks = [
        "/content/recession_audit/artsyn",
        "/content/ARTSyn",
        "/content/artsyn",
    ]
    for p in fallbacks:
        if os.path.exists(p):
            return p

    # return cfg value even if missing so the error message is informative
    return cand or "/content/recession_audit/artsyn"


def generate_synth_from_train(train_df: pd.DataFrame, gen_name: str) -> pd.DataFrame:
    """
    Leakage-safe synth generation (per split):
      - fits generator on train_df only
      - samples synthetic rows
      - returns DataFrame with FEATURE_COLS + LABEL_COL + COUNTRY_COL
    """
    gen = str(gen_name).strip()
    epochs = int(getattr(cfg, "GEN_EPOCHS", 300))

    n_samples_cfg = getattr(cfg, "SYNTH_N_SAMPLES", None)
    n_samples = len(train_df) if n_samples_cfg is None else int(n_samples_cfg)

    repo_root = _resolve_repo_root()

    # Try multiple keyword variants (ARTSyn registries vary)
    if gen == "SB-GAN":
        keywords = ["SBGAN", "sbGAN", "SB-GAN", "sbgan"]
    elif gen == "ctdGAN":
        keywords = ["CTDGAN", "ctdGAN", "CTD-GAN", "ctdgan"]
    else:
        raise ValueError(f"Unsupported gen_name='{gen}'. Only 'SB-GAN' and 'ctdGAN' are supported.")

    last_err = None
    synth_df = None
    for kw in keywords:
        try:
            synth_df = fit_and_generate_sbgan_or_ctdgan(
                train_df=train_df,
                feature_cols=cfg.FEATURE_COLS,
                label_col=cfg.LABEL_COL,
                country_col=cfg.COUNTRY_COL,
                n_samples=n_samples,
                seed=cfg.SEED,
                epochs=epochs,
                repo_root=repo_root,
                keyword=kw,
            )
            last_err = None
            break
        except Exception as e:
            last_err = e

    if synth_df is None:
        raise RuntimeError(
            f"ARTSyn synth generation failed for gen='{gen}'. "
            f"Tried keywords={keywords} under repo_root='{repo_root}'. "
            f"Last error: {last_err}"
        )

    # Hard leakage guard: synth countries must be subset of train countries
    allowed = set(train_df[cfg.COUNTRY_COL].dropna().astype(str).unique())
    got = set(synth_df[cfg.COUNTRY_COL].dropna().astype(str).unique())
    if not got.issubset(allowed):
        raise ValueError(f"Leakage: synth has countries not in training: {sorted(got - allowed)}")

    # Enforce numeric features
    for c in cfg.FEATURE_COLS:
        synth_df[c] = pd.to_numeric(synth_df[c], errors="coerce")

    synth_df[cfg.LABEL_COL] = (
        pd.to_numeric(synth_df[cfg.LABEL_COL], errors="coerce").fillna(0).astype(int)
    )
    synth_df[cfg.COUNTRY_COL] = synth_df[cfg.COUNTRY_COL].astype(str)

    synth_df = synth_df.dropna(subset=cfg.FEATURE_COLS + [cfg.LABEL_COL, cfg.COUNTRY_COL]).reset_index(drop=True)
    return synth_df
