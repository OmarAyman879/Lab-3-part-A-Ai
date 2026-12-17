"""load.py - Reading the two datasets from disk."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def simplify_column_name(column_name):
    """Lower-case a column name and keep only letters and digits.
    Example: 'Median_House_Value' -> 'medianhousevalue'
    (so we do not care how the CSV file spells the column names).
    """
    return "".join(character for character in column_name.lower() if character.isalnum())


def load_california_housing(csv_file_path):
    """Read the California houses CSV.
    Returns: house_features (table of the 13 input columns),
             house_values (1D array = Median House Value in dollars)
    """
    housing_table = pd.read_csv(csv_file_path)
    housing_table = housing_table.dropna()  # remove rows with missing numbers

    # Find the column that holds the median house value
    target_column_name = None
    for column_name in housing_table.columns:
        if "housevalue" in simplify_column_name(column_name):
            target_column_name = column_name

    if target_column_name is None:
        raise ValueError("Could not find the 'Median House Value' column in " + csv_file_path)

    house_values = housing_table[target_column_name].to_numpy(dtype=float)
    house_features = housing_table.drop(columns=[target_column_name])
    return house_features, house_values


def load_gtzan_features(csv_file_path):
    """Read features_30_sec.csv and drop the 'filename' and 'length' columns.
    Returns: audio_features (table of the 57 numeric columns),
             genre_names (1D array of text labels such as 'jazz')
    """
    music_table = pd.read_csv(csv_file_path)

    columns_to_drop = []
    for column_name in music_table.columns:
        if column_name.lower() in ("filename", "length"):
            columns_to_drop.append(column_name)
    music_table = music_table.drop(columns=columns_to_drop)

    genre_names = music_table["label"].to_numpy()
    audio_features = music_table.drop(columns=["label"])
    return audio_features, genre_names


def encode_genre_labels(genre_names):
    """Turn genre text (blues, jazz, ...) into numbers 0..9.
    Returns: genre_numbers (1D int array), genre_list (list where index = number)
    """
    label_encoder = LabelEncoder()
    genre_numbers = label_encoder.fit_transform(genre_names)
    genre_list = list(label_encoder.classes_)
    return genre_numbers, genre_list