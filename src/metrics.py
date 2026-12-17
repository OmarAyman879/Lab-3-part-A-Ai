"""metrics.py - Evaluation measures (thin wrappers around sklearn.metrics)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (mean_squared_error, r2_score, accuracy_score,
                             precision_recall_fscore_support, confusion_matrix)


def evaluate_regression(true_values, predicted_values):
    """Returns: mean_squared_error_value, r_squared_value"""
    mean_squared_error_value = mean_squared_error(true_values, predicted_values)
    r_squared_value = r2_score(true_values, predicted_values)
    return mean_squared_error_value, r_squared_value


def evaluate_classification(true_labels, predicted_labels):
    """Returns a dictionary with: accuracy, precision, recall, f_score (macro average:
    the average over all genres, each genre counts the same) and confusion_matrix."""
    precision, recall, f_score, _ = precision_recall_fscore_support(
        true_labels, predicted_labels, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(true_labels, predicted_labels),
        "precision": precision,
        "recall": recall,
        "f_score": f_score,
        "confusion_matrix": confusion_matrix(true_labels, predicted_labels),
    }


def print_classification_report(report_dictionary, genre_names):
    """Print the dictionary above in a readable way."""
    print(f"Accuracy : {report_dictionary['accuracy']:.4f}")
    print(f"Precision: {report_dictionary['precision']:.4f}  (macro average)")
    print(f"Recall   : {report_dictionary['recall']:.4f}  (macro average)")
    print(f"F-score  : {report_dictionary['f_score']:.4f}  (macro average)")
    print("Confusion matrix (rows = real genre, columns = predicted genre):")
    confusion_table = pd.DataFrame(report_dictionary["confusion_matrix"],
                                   index=genre_names, columns=genre_names)
    print(confusion_table.to_string())