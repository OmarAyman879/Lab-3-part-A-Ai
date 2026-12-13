"""inference.py - Sample predictions for the report."""
import numpy as np


def show_house_price_samples(regression_model, test_features, test_values, number_of_samples=5):
    """Print predicted vs real house value for a few test houses."""
    pass


def show_genre_samples(predict_function, test_features, test_labels, genre_names,
                       number_of_samples=5):
    """Print predicted vs real genre for a few test songs.
    predict_function: takes features, returns label numbers (softmax / kmeans / dbscan)."""
    pass