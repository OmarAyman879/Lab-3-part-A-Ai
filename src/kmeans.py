"""kmeans.py - K-Means using sklearn.cluster.KMeans."""
from sklearn.cluster import KMeans


def fit_kmeans(reduced_train, number_of_clusters, seed=42):
    """Fit on the reduced TRAIN samples only (no labels).
    Returns: fitted kmeans_model (kmeans_model.labels_ = train cluster numbers)"""
    pass


def predict_clusters(kmeans_model, reduced_samples):
    """Nearest centroid for every sample (kmeans_model.predict)."""
    pass