"""clustering.py - Using K-Means / DBSCAN as classifiers.
Pipeline: scale -> PCA (fit on train only) -> cluster train -> label clusters by
majority -> predict validation/test -> tune on validation -> test once."""
import numpy as np
from sklearn.decomposition import PCA
import kmeans
import dbscan
from kmeans import check_samples


def reduce_with_pca(scaled_train, scaled_validation, scaled_test, number_of_components):
    """Fit PCA on TRAIN only, then transform the three sets.
    Returns: reduced_train, reduced_validation, reduced_test"""
    scaled_train = check_samples(scaled_train, "scaled_train")
    scaled_validation = check_samples(scaled_validation, "scaled_validation")
    scaled_test = check_samples(scaled_test, "scaled_test")

    largest_allowed = min(scaled_train.shape)
    if not 1 <= number_of_components <= largest_allowed:
        raise ValueError(f"number_of_components must be between 1 and {largest_allowed}, "
                         f"got {number_of_components}")

    # "full" is exact, so the first k columns of a large PCA equal a k-component PCA.
    pca = PCA(n_components=number_of_components, svd_solver="full")
    reduced_train = pca.fit_transform(scaled_train)
    # Validation and test are only projected, so nothing is learned from them.
    # (PCA.transform rejects empty input, so empty sets are handled separately.)
    reduced_validation, reduced_test = (
        pca.transform(samples) if len(samples) else np.empty((0, number_of_components))
        for samples in (scaled_validation, scaled_test))
    return reduced_train, reduced_validation, reduced_test


def _most_frequent_label(labels):
    """Most common value in labels (a tie goes to the smallest label)."""
    values, counts = np.unique(labels, return_counts=True)
    return values[np.argmax(counts)]


def label_clusters_by_majority(train_cluster_numbers, train_labels):
    """Most frequent train label inside each cluster (ignore DBSCAN noise = -1).
    Returns: dictionary {cluster_number: genre_label}"""
    train_cluster_numbers = np.asarray(train_cluster_numbers)
    train_labels = np.asarray(train_labels)
    if len(train_cluster_numbers) != len(train_labels):
        raise ValueError("train_cluster_numbers and train_labels must have the same length")

    keep = train_cluster_numbers != -1
    clusters, cluster_index = np.unique(train_cluster_numbers[keep], return_inverse=True)
    if len(clusters) == 0:
        return {}
    labels, label_index = np.unique(train_labels[keep], return_inverse=True)

    # Count every (cluster, label) pair that occurs, in one pass over the data.
    # This stays fast and small even with thousands of clusters.
    pairs, counts = np.unique(cluster_index * len(labels) + label_index, return_counts=True)
    pair_cluster, pair_label = np.divmod(pairs, len(labels))

    # Sort by cluster, then largest count, then smallest label: the first row of
    # each cluster is its majority label.
    order = np.lexsort((pair_label, -counts, pair_cluster))
    _, first_row = np.unique(pair_cluster[order], return_index=True)
    return dict(zip(clusters, labels[pair_label[order][first_row]]))


def clusters_to_labels(cluster_numbers, cluster_to_label, default_label):
    """Translate cluster numbers into genre labels."""
    # default_label covers clusters without a label (noise, or no cluster found).
    return np.array([cluster_to_label.get(number, default_label)
                     for number in cluster_numbers])


def run_kmeans_classifier(reduced_train, train_labels, reduced_samples_to_predict,
                          number_of_clusters):
    """Returns: predicted_labels"""
    model = kmeans.fit_kmeans(reduced_train, number_of_clusters)
    cluster_to_label = label_clusters_by_majority(model.labels_, train_labels)
    cluster_numbers = kmeans.predict_clusters(model, reduced_samples_to_predict)
    return clusters_to_labels(cluster_numbers, cluster_to_label,
                              _most_frequent_label(train_labels))


def run_dbscan_classifier(reduced_train, train_labels, reduced_samples_to_predict,
                          epsilon, min_samples):
    """Returns: predicted_labels"""
    model = dbscan.fit_dbscan(reduced_train, epsilon, min_samples)
    cluster_to_label = label_clusters_by_majority(model.labels_, train_labels)
    cluster_numbers = dbscan.predict_clusters(model, reduced_samples_to_predict)
    return clusters_to_labels(cluster_numbers, cluster_to_label,
                              _most_frequent_label(train_labels))


def _reduced_versions(scaled_train, scaled_validation, component_options):
    """Yield (number_of_components, reduced_train, reduced_validation) for each option.
    PCA is fitted only ONCE (with the largest option) and then columns are cut off."""
    scaled_train = check_samples(scaled_train, "scaled_train")
    largest_allowed = min(scaled_train.shape)
    valid_options = [n for n in component_options if 1 <= n <= largest_allowed]
    if not valid_options:
        return
    reduced_train, reduced_validation, _ = reduce_with_pca(
        scaled_train, scaled_validation, scaled_validation[:0], max(valid_options))
    for number_of_components in valid_options:
        yield (number_of_components,
               reduced_train[:, :number_of_components],
               reduced_validation[:, :number_of_components])


def _check_validation_set(scaled_validation, validation_labels):
    if len(validation_labels) == 0 or len(scaled_validation) != len(validation_labels):
        raise ValueError("validation set is empty or its labels do not match its samples")


def tune_kmeans(scaled_train, train_labels, scaled_validation, validation_labels,
                component_options, cluster_count_options):
    """Returns: best_number_of_components, best_number_of_clusters"""
    _check_validation_set(scaled_validation, validation_labels)
    validation_labels = np.asarray(validation_labels)
    cluster_count_options = list(cluster_count_options)  # it is looped over many times
    best_accuracy = -1.0
    best_parameters = None

    # Grid search: try every combination and keep the best validation accuracy.
    for number_of_components, reduced_train, reduced_validation in _reduced_versions(
            scaled_train, scaled_validation, component_options):
        for number_of_clusters in cluster_count_options:
            # Skip impossible values instead of stopping the whole search.
            if not 1 <= number_of_clusters <= len(reduced_train):
                continue
            predictions = run_kmeans_classifier(
                reduced_train, train_labels, reduced_validation, number_of_clusters)
            accuracy = np.mean(predictions == validation_labels)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_parameters = (number_of_components, number_of_clusters)

    if best_parameters is None:
        raise ValueError("no valid parameter combination for K-Means")
    return best_parameters


def tune_dbscan(scaled_train, train_labels, scaled_validation, validation_labels,
                component_options, epsilon_options, min_samples_options):
    """Returns: best_number_of_components, best_epsilon, best_min_samples"""
    _check_validation_set(scaled_validation, validation_labels)
    validation_labels = np.asarray(validation_labels)
    epsilon_options = list(epsilon_options)
    min_samples_options = list(min_samples_options)
    best_accuracy = -1.0
    best_parameters = None

    for number_of_components, reduced_train, reduced_validation in _reduced_versions(
            scaled_train, scaled_validation, component_options):
        # Smallest epsilon first: once one is too big for memory, all larger ones are too.
        for epsilon in sorted(epsilon_options):
            try:
                for min_samples in min_samples_options:
                    predictions = run_dbscan_classifier(
                        reduced_train, train_labels, reduced_validation,
                        epsilon, min_samples)
                    accuracy = np.mean(predictions == validation_labels)
                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        best_parameters = (number_of_components, epsilon, min_samples)
            except MemoryError as error:
                print(f"Skipping larger epsilon values: {error}")
                break

    if best_parameters is None:
        raise ValueError("no valid parameter combination for DBSCAN")
    return best_parameters
