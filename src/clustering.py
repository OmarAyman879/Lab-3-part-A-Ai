"""clustering.py - Using K-Means / DBSCAN as classifiers.
Pipeline: scale -> PCA (fit on train only) -> cluster train -> label clusters by
majority -> predict validation/test -> tune on validation -> test once."""
import numpy as np
from sklearn.decomposition import PCA
import kmeans
import dbscan


def reduce_with_pca(scaled_train, scaled_validation, scaled_test, number_of_components):
    """Fit PCA on TRAIN only, then transform the three sets.
    Returns: reduced_train, reduced_validation, reduced_test"""
    pass


def label_clusters_by_majority(train_cluster_numbers, train_labels):
    """Most frequent train label inside each cluster (ignore DBSCAN noise = -1).
    Returns: dictionary {cluster_number: genre_label}"""
    pass


def clusters_to_labels(cluster_numbers, cluster_to_label, default_label):
    """Translate cluster numbers into genre labels."""
    pass


def run_kmeans_classifier(reduced_train, train_labels, reduced_samples_to_predict,
                          number_of_clusters):
    """Returns: predicted_labels"""
    pass


def run_dbscan_classifier(reduced_train, train_labels, reduced_samples_to_predict,
                          epsilon, min_samples):
    """Returns: predicted_labels"""
    pass


def tune_kmeans(scaled_train, train_labels, scaled_validation, validation_labels,
                component_options, cluster_count_options):
    """Returns: best_number_of_components, best_number_of_clusters"""
    pass


def tune_dbscan(scaled_train, train_labels, scaled_validation, validation_labels,
                component_options, epsilon_options, min_samples_options):
    """Returns: best_number_of_components, best_epsilon, best_min_samples"""
    pass