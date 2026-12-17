"""regression.py - Linear regression variants.

Variants compared in the lab:
  1. Batch gradient descent, no L1      (our own class below)
  2. Batch gradient descent + L1        (our own class below)
  3. Stochastic gradient descent, no L1 (sklearn SGDRegressor)
  4. Stochastic gradient descent + L1   (sklearn SGDRegressor)
  Extra references: LinearRegression (closed form) and Lasso (L1, closed-form style solver).

Note: sklearn has no "batch gradient descent" model (SGDRegressor.partial_fit still
updates sample by sample), so the batch version is written by hand - it is short.

All train_* functions take house values in DOLLARS. Inside, the values are divided by
TARGET_UNIT so the numbers are small and gradient descent behaves well.
Use predict_house_values() to get predictions back in dollars.
"""
import numpy as np
from sklearn.linear_model import LinearRegression, Lasso, SGDRegressor
import metrics

# Houses cost about 100,000 - 500,000 dollars. We train on "units of 100,000 dollars".
TARGET_UNIT = 100000


class BatchGradientDescentRegressor:
    """Linear regression trained with batch gradient descent.
    Every step uses ALL training samples.
    Loss = mean((prediction - real)^2) + l1_strength * sum(|weights|)
    l1_strength = 0 means no L1 regularization.
    """

    def __init__(self, learning_rate=0.05, number_of_epochs=1000, l1_strength=0.0):
        self.learning_rate = learning_rate
        self.number_of_epochs = number_of_epochs
        self.l1_strength = l1_strength
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def fit(self, features, target_values):
        features = np.asarray(features, dtype=float)
        target_values = np.asarray(target_values, dtype=float)
        number_of_samples, number_of_features = features.shape

        self.weights = np.zeros(number_of_features)
        self.bias = 0.0
        self.loss_history = []

        for epoch_number in range(self.number_of_epochs):
            predicted_values = features @ self.weights + self.bias
            errors = predicted_values - target_values

            # Gradient of the mean squared error part
            weights_gradient = (2 / number_of_samples) * (features.T @ errors)
            bias_gradient = (2 / number_of_samples) * errors.sum()

            # Gradient of the L1 part (the bias is not penalized)
            weights_gradient = weights_gradient + self.l1_strength * np.sign(self.weights)

            self.weights = self.weights - self.learning_rate * weights_gradient
            self.bias = self.bias - self.learning_rate * bias_gradient

            loss_value = np.mean(errors ** 2) + self.l1_strength * np.sum(np.abs(self.weights))
            self.loss_history.append(loss_value)
        return self

    def predict(self, features):
        return np.asarray(features, dtype=float) @ self.weights + self.bias


def train_linear_regression(train_features, train_values):
    """Plain linear regression (closed-form solution). Returns the fitted model."""
    model = LinearRegression()
    model.fit(train_features, train_values / TARGET_UNIT)
    return model


def train_lasso_regression(train_features, train_values, l1_strength):
    """Linear regression with L1 penalty (Lasso). Returns the fitted model."""
    model = Lasso(alpha=l1_strength, max_iter=10000)
    model.fit(train_features, train_values / TARGET_UNIT)
    return model


def train_batch_gradient_descent(train_features, train_values, l1_strength=0.0,
                                 learning_rate=0.05, number_of_epochs=1000):
    """Batch gradient descent. l1_strength = 0 -> no L1. Returns the fitted model."""
    model = BatchGradientDescentRegressor(learning_rate, number_of_epochs, l1_strength)
    model.fit(train_features, train_values / TARGET_UNIT)
    return model


def train_stochastic_gradient_descent(train_features, train_values, l1_strength=0.0,
                                      learning_rate=0.01, number_of_epochs=1000):
    """Stochastic gradient descent (sklearn SGDRegressor): one sample per update.
    l1_strength = 0 -> no L1 penalty. Returns the fitted model.
    (sklearn's loss has a 1/2 factor, so its alpha is about half of our lambda - fine for tuning.)
    """
    penalty_type = "l1" if l1_strength > 0 else None
    model = SGDRegressor(loss="squared_error", penalty=penalty_type, alpha=l1_strength,
                         learning_rate="constant", eta0=learning_rate,
                         max_iter=number_of_epochs, tol=1e-5, random_state=42)
    model.fit(train_features, train_values / TARGET_UNIT)
    return model


def predict_house_values(model, features):
    """Predicted house values in DOLLARS."""
    return model.predict(features) * TARGET_UNIT


def evaluate_regression_model(model, features, true_values):
    """Returns: mean_squared_error_value (dollars^2), r_squared_value"""
    predicted_values = predict_house_values(model, features)
    return metrics.evaluate_regression(true_values, predicted_values)


def tune_l1_strength(train_features, train_values, validation_features, validation_values,
                     l1_strength_options, train_function):
    """Try every l1_strength and keep the one with the lowest validation MSE.
    train_function(features, values, l1_strength) must return a fitted model.
    Returns: best_l1_strength
    """
    best_l1_strength = l1_strength_options[0]
    lowest_validation_error = float("inf")

    for l1_strength in l1_strength_options:
        model = train_function(train_features, train_values, l1_strength)
        validation_error, _ = evaluate_regression_model(model, validation_features, validation_values)
        if validation_error < lowest_validation_error:
            lowest_validation_error = validation_error
            best_l1_strength = l1_strength
    return best_l1_strength