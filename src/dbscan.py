"""dbscan.py - DBSCAN using sklearn.cluster.DBSCAN.

sklearn's DBSCAN has NO predict method, so we write it ourselves:
a new sample gets the cluster of its nearest CORE training sample
(use dbscan_model.components_ and the labels of those core samples).
"""
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances_argmin
from sklearn.neighbors import NearestNeighbors
from kmeans import check_samples

# sklearn's DBSCAN keeps the neighbour list of EVERY point in memory, so memory can
# grow with (number of samples)^2. This limit is about 400 MB of neighbour indices.
MAX_STORED_NEIGHBORS = 50_000_000


def estimate_stored_neighbors(samples, epsilon, probe_size=500):
    """Estimate the total neighbour-list size from a random subset of the points."""
    random_generator = np.random.default_rng(42)
    probe = samples[random_generator.choice(len(samples), min(probe_size, len(samples)),
                                            replace=False)]
    searcher = NearestNeighbors(radius=epsilon).fit(samples)
    # One point at a time, so the estimate itself needs very little memory.
    total = sum(len(searcher.radius_neighbors(point[None, :], return_distance=False)[0])
                for point in probe)
    return total / len(probe) * len(samples)


def fit_dbscan(reduced_train, epsilon, min_samples):
    """Returns: fitted dbscan_model (labels_ = cluster numbers, -1 = noise)"""
    # epsilon: neighbourhood radius.
    # min_samples: points needed inside that radius (itself included) to be a core point.
    reduced_train = check_samples(reduced_train, "reduced_train")
    if len(reduced_train) == 0:
        raise ValueError("reduced_train is empty")
    if not epsilon > 0 or min_samples < 1:
        raise ValueError("epsilon must be > 0 and min_samples must be >= 1")

    # Only large inputs can exceed the limit, so small ones skip the estimate.
    if len(reduced_train) ** 2 > MAX_STORED_NEIGHBORS:
        estimate = estimate_stored_neighbors(reduced_train, epsilon)
        if estimate > MAX_STORED_NEIGHBORS:
            raise MemoryError(f"DBSCAN with epsilon={epsilon} would store about "
                              f"{estimate:,.0f} neighbours; use a smaller epsilon")

    dbscan_model = DBSCAN(eps=epsilon, min_samples=min_samples)
    dbscan_model.fit(reduced_train)
    return dbscan_model


def get_core_samples_and_clusters(dbscan_model):
    """Returns: core_samples, core_cluster_numbers
    (dbscan_model.components_ and dbscan_model.labels_[dbscan_model.core_sample_indices_])"""
    core_samples = dbscan_model.components_
    core_cluster_numbers = dbscan_model.labels_[dbscan_model.core_sample_indices_]
    return core_samples, core_cluster_numbers


def predict_clusters(dbscan_model, reduced_samples):
    """Cluster of the nearest core training sample for every sample."""
    reduced_samples = check_samples(reduced_samples, "reduced_samples")
    core_samples, core_cluster_numbers = get_core_samples_and_clusters(dbscan_model)

    # If epsilon is too small (or min_samples too large) there are no core points,
    # so there is no cluster to assign: mark every sample as noise.
    if len(core_samples) == 0 or len(reduced_samples) == 0:
        return np.full(len(reduced_samples), -1, dtype=int)

    # sklearn works through the distances in blocks, so memory stays bounded.
    # Index of the closest core sample (Euclidean distance) for every new sample.
    nearest_core = pairwise_distances_argmin(reduced_samples, core_samples)
    return core_cluster_numbers[nearest_core]
