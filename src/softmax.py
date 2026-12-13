"""softmax.py - Softmax regression using sklearn.

LogisticRegression with multi_class='multinomial' is softmax regression.
"""
from sklearn.linear_model import LogisticRegression


def train_softmax(train_features, train_labels, regularization_strength=1.0,
                  max_iterations=1000):
    """Fit LogisticRegression(multi_class='multinomial'). Returns the fitted model."""
    pass


def predict_labels(softmax_model, features):
    pass


def predict_probabilities(softmax_model, features):
    pass


def tune_softmax(train_features, train_labels, validation_features, validation_labels,
                 regularization_options):
    """Pick the regularization strength with the best validation accuracy.
    Returns: best_regularization_strength"""
    pass