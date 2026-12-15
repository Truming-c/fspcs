"""Fixed XYZ graph propagation for query predictions."""

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.special import softmax


def transition(neighbors):
    n, k = neighbors.shape
    a = sparse.csr_matrix(
        (np.ones(n * k), (np.repeat(np.arange(n), k), neighbors.ravel())), shape=(n, n))
    a = a.maximum(a.T)
    deg = np.asarray(a.sum(1)).ravel()
    norm = sparse.diags(1 / np.sqrt(deg))
    return (norm @ a @ norm).tocsr()


def propagate(probability, neighbors):
    s = transition(neighbors)
    z = probability.copy()
    for _ in range(30):
        z = .5 * probability + .5 * (s @ z)
    residual = float(np.abs(z - .5 * probability - .5 * (s @ z)).max())
    return z.astype(np.float32), residual


def predict(logits, coord):
    """Propagate class probabilities for one query cloud."""
    if len(coord) <= 10 or not np.isfinite(coord).all():
        raise ValueError("XYZ propagation requires more than ten finite query points")
    if logits.ndim != 2 or len(logits) != len(coord) or not np.isfinite(logits).all():
        raise ValueError("Invalid logits for XYZ propagation")
    _, candidates = cKDTree(coord).query(coord, k=11, workers=4)
    neighbors = np.stack([row[row != i][:10]
                          for i, row in enumerate(candidates)]).astype(np.int32)
    probability = softmax(logits.astype(np.float64), axis=1)
    propagated, _ = propagate(probability, neighbors)
    return propagated.argmax(-1).astype(np.uint8)
