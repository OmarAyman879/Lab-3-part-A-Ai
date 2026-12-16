"""kmeans.py - K-Means using sklearn.cluster.KMeans."""
import numpy as np
from sklearn.cluster import KMeans


def check_samples(samples, name="samples"):
    """Validate a 2D table of features (also used by dbscan.py and clustering.py)."""
    samples = np.asarray(samples)
    if samples.ndim != 2 or samples.shape[1] == 0:
        raise ValueError(f"{name} must be a 2D array (samples x features), got shape {samples.shape}")
    if not np.issubdtype(samples.dtype, np.number):
        samples = samples.astype(float)
    if not np.isfinite(samples).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return samples


def fit_kmeans(reduced_train, number_of_clusters, seed=42):
    """Fit on the reduced TRAIN samples only (no labels).
    Returns: fitted kmeans_model (kmeans_model.labels_ = train cluster numbers)"""
    reduced_train = check_samples(reduced_train, "reduced_train")
    if not 1 <= number_of_clusters <= len(reduced_train):
        raise ValueError(f"number_of_clusters must be between 1 and {len(reduced_train)}, "
                         f"got {number_of_clusters}")
    # n_init=10: run from 10 different starting centroids and keep the best run
    # (lowest inertia), so one unlucky initialization does not decide the result.
    kmeans_model = KMeans(n_clusters=number_of_clusters, n_init=10, random_state=seed)
    kmeans_model.fit(reduced_train)
    return kmeans_model


def predict_clusters(kmeans_model, reduced_samples):
    """Nearest centroid for every sample (kmeans_model.predict)."""
    reduced_samples = check_samples(reduced_samples, "reduced_samples")
    if len(reduced_samples) == 0:
        return np.empty(0, dtype=int)
    # predict needs the same number type as the data used for fitting.
    return kmeans_model.predict(reduced_samples.astype(kmeans_model.cluster_centers_.dtype))
