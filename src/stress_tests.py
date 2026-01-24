import src.config as cfg
from src.audit_adv import manifold_precision_recall, feature_shock

def run_stress_tests(real_X, synth_X):
    out = {}
    for t in cfg.STRESS_TESTS:
        feat = t["feature"]
        if feat not in cfg.FEATURE_COLS:
            continue
        idx = cfg.FEATURE_COLS.index(feat)
        shocked = feature_shock(synth_X, idx, t["delta"])
        pr = manifold_precision_recall(real_X, shocked)
        out[f"{t['name']}_precision"] = pr["manifold_precision"]
        out[f"{t['name']}_recall"] = pr["manifold_recall"]
    return out
