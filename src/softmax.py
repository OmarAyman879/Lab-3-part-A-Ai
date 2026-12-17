"""softmax.py - Softmax regression using sklearn.

LogisticRegression with the default 'lbfgs' solver and more than 2 classes
IS softmax (multinomial) regression, so no extra option is needed.
"""
from sklearn.linear_model import LogisticRegression
import metrics


def train_softmax(train_features, train_labels, inverse_regularization_c=1.0,
                  max_iterations=2000):
    """Fit softmax regression. Returns the fitted model.
    inverse_regularization_c (sklearn's C): SMALLER value = STRONGER regularization.
    """
    model = LogisticRegression(C=inverse_regularization_c, max_iter=max_iterations)
    model.fit(train_features, train_labels)
    return model


def predict_labels(softmax_model, features):
    return softmax_model.predict(features)


def predict_probabilities(softmax_model, features):
    return softmax_model.predict_proba(features)


def tune_softmax(train_features, train_labels, validation_features, validation_labels,
                 c_options):
    """Pick the C value with the best validation accuracy. Returns: best_c"""
    best_c = c_options[0]
    best_validation_accuracy = -1.0

    for c_value in c_options:
        model = train_softmax(train_features, train_labels, c_value)
        validation_predictions = predict_labels(model, validation_features)
        validation_accuracy = metrics.evaluate_classification(
            validation_labels, validation_predictions)["accuracy"]
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_c = c_value
    return best_c