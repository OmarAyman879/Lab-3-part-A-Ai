"""metrics.py - Evaluation measures (thin wrappers around sklearn.metrics)."""
from sklearn.metrics import (mean_squared_error, r2_score, accuracy_score,
                             precision_recall_fscore_support, confusion_matrix)


def evaluate_regression(true_values, predicted_values):
    """Returns: mean_squared_error_value, r_squared_value"""
    pass


def evaluate_classification(true_labels, predicted_labels):
    """Returns a dictionary with: accuracy, precision, recall, f_score (macro average)
    and confusion_matrix."""
    pass


def print_classification_report(report_dictionary, genre_names):
    """Print the dictionary above in a readable way."""
    pass