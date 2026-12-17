"""split.py - Train / validation / test splitting and feature scaling."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42


def split_into_three_parts(features, targets, seed, keep_class_ratio):
    """Shared helper: 70% train, 15% validation, 15% test."""
    class_ratio_for_first_cut = targets if keep_class_ratio else None

    # First cut: 70% for training, 30% left over
    train_features, rest_features, train_targets, rest_targets = train_test_split(
        features, targets, test_size=0.30, random_state=seed,
        stratify=class_ratio_for_first_cut)

    # Second cut: split the 30% in half -> 15% validation + 15% test
    class_ratio_for_second_cut = rest_targets if keep_class_ratio else None
    validation_features, test_features, validation_targets, test_targets = train_test_split(
        rest_features, rest_targets, test_size=0.50, random_state=seed,
        stratify=class_ratio_for_second_cut)

    return (train_features, validation_features, test_features,
            train_targets, validation_targets, test_targets)


def split_randomly(features, targets, seed=RANDOM_SEED):
    """70% train / 15% validation / 15% test, random (used for regression).
    Returns: train_features, validation_features, test_features,
             train_targets, validation_targets, test_targets
    """
    return split_into_three_parts(features, targets, seed, keep_class_ratio=False)


def split_stratified(features, labels, seed=RANDOM_SEED):
    """70% / 15% / 15% split that keeps the same genre ratio in every part
    (used for classification and clustering). Use the SAME split for all models.
    Returns: same 6 values as split_randomly
    """
    return split_into_three_parts(features, labels, seed, keep_class_ratio=True)


def scale_features(train_features, validation_features, test_features):
    """Standardize features (mean 0, standard deviation 1).
    The mean/std are learned from the TRAIN set only, then applied to all three sets.
    Returns: scaled_train, scaled_validation, scaled_test (numpy arrays)
    """
    feature_scaler = StandardScaler()
    scaled_train = feature_scaler.fit_transform(train_features)
    scaled_validation = feature_scaler.transform(validation_features)
    scaled_test = feature_scaler.transform(test_features)
    return scaled_train, scaled_validation, scaled_test