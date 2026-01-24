import numpy as np
import src.config as cfg
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from scipy.stats import energy_distance

def fidelity_metrics(real_X, synth_X):
    pca = PCA(
        n_components=min(cfg.PCA_COMPONENTS, real_X.shape[1]),
        random_state=cfg.SEED,
    )
    r = pca.fit_transform(real_X)
    s = pca.transform(synth_X)

    # Energy distance: univariate per PCA component
    eds = [energy_distance(r[:, j], s[:, j]) for j in range(r.shape[1])]
    energy = float(np.mean(eds))

    # Correlation loss in PCA space (nan-safe)
    rc = np.nan_to_num(np.corrcoef(r.T), nan=0.0, posinf=0.0, neginf=0.0)
    sc = np.nan_to_num(np.corrcoef(s.T), nan=0.0, posinf=0.0, neginf=0.0)
    corr_loss = float(np.linalg.norm(rc - sc, ord="fro"))

    return {
        "energy_dist": energy,
        "corr_loss": corr_loss,
    }


def subspace_purity(synth_X, regime_labels, k=None):
    """
    Purity of local neighborhoods in synth_X.
    IMPORTANT: exclude self-neighbor to avoid inflated purity.
    """
    if k is None:
        k = cfg.K_NEIGHBORS_PURITY

    k_eff = int(k) + 1  # +1 so we can drop self
    nn = NearestNeighbors(n_neighbors=k_eff).fit(synth_X)
    _, idx = nn.kneighbors(synth_X)

    # Drop self (first neighbor is the point itself when querying training data)
    idx = idx[:, 1:]

    labels = np.asarray(regime_labels)
    pur = [np.mean(labels[idx[i]] == labels[i]) for i in range(len(synth_X))]
    return {"subspace_purity": float(np.mean(pur))}


def stability_metrics(probabilities, threshold=0.5):
    p = np.asarray(probabilities, dtype=float)
    if len(p) < 2:
        return {"flip_rate": 0.0, "volatility": 0.0}

    states = (p >= threshold).astype(int)
    n_transitions = len(states) - 1
    flips = float(np.sum(np.abs(np.diff(states))) / max(1, n_transitions))

    vol = float(np.std(np.diff(p)))
    return {"flip_rate": flips, "volatility": vol}
