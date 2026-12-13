"""split.py - Train / validation / test splitting and feature scaling."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42


def split_randomly(features, targets, seed=RANDOM_SEED):
    """70% train / 15% validation / 15% test, random (used for regression).
    Hint: call train_test_split twice (70/30, then split the 30% in half).
    Returns: train_features, validation_features, test_features,
             train_targets, validation_targets, test_targets
    """
    pass


def split_stratified(features, labels, seed=RANDOM_SEED):
    """70% / 15% / 15% split that keeps the same genre ratio in every part
    (used for classification and clustering). Use the SAME split for all models.
    Hint: train_test_split(..., stratify=labels).
    Returns: same 6 values as split_randomly
    """
    pass


def scale_features(train_features, validation_features, test_features):
    """Standardize features. Learn mean/std from the TRAIN set only,
    then apply them to validation and test.
    Hint: StandardScaler (fit on train only).
    Returns: scaled_train, scaled_validation, scaled_test
    """
    pass