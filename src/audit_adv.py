import numpy as np
import src.config as cfg
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

def manifold_precision_recall(real_X, synth_X, k=None):
    if k is None:
        k = cfg.MANIFOLD_K

    pca = PCA(n_components=cfg.PCA_COMPONENTS, random_state=cfg.SEED)
    r = pca.fit_transform(real_X)
    s = pca.transform(synth_X)

    nn_r = NearestNeighbors(n_neighbors=k).fit(r)
    d_r, _ = nn_r.kneighbors(r)
    rad_r = d_r[:, -1]

    d_s, i_s = nn_r.kneighbors(s, n_neighbors=1)
    precision = float(np.mean(d_s[:, 0] <= rad_r[i_s[:, 0]]))

    nn_s = NearestNeighbors(n_neighbors=k).fit(s)
    d_ss, _ = nn_s.kneighbors(s)
    rad_s = d_ss[:, -1]

    d_rr, i_rr = nn_s.kneighbors(r, n_neighbors=1)
    recall = float(np.mean(d_rr[:, 0] <= rad_s[i_rr[:, 0]]))

    return {"manifold_precision": precision, "manifold_recall": recall}

def feature_shock(X, feature_index, delta):
    Y = X.copy()
    Y[:, feature_index] += delta
    return Y
