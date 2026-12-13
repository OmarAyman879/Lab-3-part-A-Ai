"""dbscan.py - DBSCAN using sklearn.cluster.DBSCAN.

sklearn's DBSCAN has NO predict method, so we write it ourselves:
a new sample gets the cluster of its nearest CORE training sample
(use dbscan_model.components_ and the labels of those core samples).
"""
import numpy as np
from sklearn.cluster import DBSCAN


def fit_dbscan(reduced_train, epsilon, min_samples):
    """Returns: fitted dbscan_model (labels_ = cluster numbers, -1 = noise)"""
    pass


def get_core_samples_and_clusters(dbscan_model):
    """Returns: core_samples, core_cluster_numbers
    (dbscan_model.components_ and dbscan_model.labels_[dbscan_model.core_sample_indices_])"""
    pass


def predict_clusters(dbscan_model, reduced_samples):
    """Cluster of the nearest core training sample for every sample."""
    pass