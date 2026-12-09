"""Anomaly score and the challenge metrics."""

import numpy as np
from sklearn.metrics import roc_auc_score


def file_score(vectors, reconstruct):
    """Mean squared reconstruction error over all vectors of one file.

    `reconstruct` maps a (n, dims) array to its (n, dims) reconstruction, so the
    same function scores a Keras model, a TFLite interpreter or a C++ port.
    """
    pred = reconstruct(vectors)
    return float(np.mean(np.mean(np.square(vectors - pred), axis=1)))


def auc_pauc(labels, scores, max_fpr=0.1):
    """AUC and pAUC (FPR range [0, max_fpr]) exactly as the official baseline computes them."""
    return roc_auc_score(labels, scores), roc_auc_score(labels, scores, max_fpr=max_fpr)
