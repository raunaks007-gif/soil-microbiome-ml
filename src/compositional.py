"""Compositional microbiome data transformations and diversity metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform


def clr_transform(counts: pd.DataFrame | np.ndarray, pseudocount: float = 0.5) -> pd.DataFrame | np.ndarray:
    """Apply centered log-ratio (CLR) transform after adding a pseudocount.

    CLR(x_i) = log(x_i + p) - mean_j(log(x_j + p)), computed row-wise per sample.
    """
    if pseudocount <= 0:
        raise ValueError("pseudocount must be > 0")
    is_df = isinstance(counts, pd.DataFrame)
    arr = counts.to_numpy(dtype=float) if is_df else np.asarray(counts, dtype=float)
    if np.any(arr < 0):
        raise ValueError("counts must be non-negative")
    log_x = np.log(arr + pseudocount)
    clr = log_x - log_x.mean(axis=1, keepdims=True)
    if is_df:
        return pd.DataFrame(clr, index=counts.index, columns=counts.columns)
    return clr


def aitchison_distance(clr_df: pd.DataFrame) -> np.ndarray:
    """Compute pairwise Aitchison distance (Euclidean distance on CLR-transformed data)."""
    return squareform(pdist(clr_df.to_numpy(dtype=float), metric="euclidean"))


def shannon_diversity(counts: pd.DataFrame) -> pd.Series:
    """Compute Shannon diversity index H = -sum(p * ln(p)) per sample."""
    arr = counts.to_numpy(dtype=float)
    totals = arr.sum(axis=1, keepdims=True)
    probs = np.divide(arr, totals, out=np.zeros_like(arr), where=totals > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(probs > 0, np.log(probs), 0.0)
    h = -(probs * log_p).sum(axis=1)
    return pd.Series(h, index=counts.index, name="shannon")


def observed_features(counts: pd.DataFrame) -> pd.Series:
    """Count number of observed genera (count > 0) per sample."""
    obs = (counts.to_numpy(dtype=float) > 0).sum(axis=1)
    return pd.Series(obs, index=counts.index, name="observed_genera")
