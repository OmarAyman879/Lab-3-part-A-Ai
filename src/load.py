"""load.py - Reading the two datasets from disk."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_california_housing(csv_file_path):
    """Read the California houses CSV.
    Returns: house_features (2D array), house_values (1D array = Median House Value)
    """
    pass


def load_gtzan_features(csv_file_path):
    """Read features_30_sec.csv, drop the 'filename' and 'length' columns.
    Returns: audio_features (2D array of 57 columns), genre_names (1D array of text labels)
    """
    pass


def encode_genre_labels(genre_names):
    """Turn genre text (blues, jazz, ...) into numbers 0..9.
    Returns: genre_numbers (1D int array), genre_list (list where index = number)
    """
    pass