"""regression.py - Linear regression variants using sklearn.

Variants to compare:
  1. Batch / closed-form  : LinearRegression (no penalty)
  2. Batch / closed-form  : Lasso (L1 penalty)
  3. Stochastic GD        : SGDRegressor(penalty=None)
  4. Stochastic GD + L1   : SGDRegressor(penalty="l1")
For a "true" batch gradient descent you can also call SGDRegressor.partial_fit
with the WHOLE training set in every epoch (see train_batch_gradient_descent).
"""
import numpy as np
from sklearn.linear_model import LinearRegression, Lasso, SGDRegressor


def train_linear_regression(train_features, train_values):
    """Plain linear regression. Returns the fitted model."""
    pass


def train_lasso_regression(train_features, train_values, l1_strength):
    """Linear regression with L1 penalty. Returns the fitted model."""
    pass


def train_stochastic_gradient_descent(train_features, train_values, use_l1,
                                      l1_strength=0.0001, learning_rate=0.01,
                                      number_of_epochs=1000):
    """SGDRegressor, with penalty='l1' if use_l1 else None. Returns the fitted model."""
    pass


def train_batch_gradient_descent(train_features, train_values, use_l1,
                                 l1_strength=0.0001, learning_rate=0.01,
                                 number_of_epochs=1000):
    """Every epoch calls partial_fit on ALL training samples at once
    (= one batch gradient step per epoch). Returns the fitted model."""
    pass


def tune_l1_strength(train_features, train_values, validation_features,
                     validation_values, l1_strength_options):
    """Pick the l1_strength with the lowest validation MSE. Returns best_l1_strength."""
    pass