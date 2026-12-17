"""inference.py - Sample predictions for the report."""
import numpy as np
import regression


def _first_samples(features, targets, number_of_samples):
    """Cut both inputs BEFORE converting them, so large test sets are not copied."""
    if len(features) != len(targets):
        raise ValueError("test features and test targets must have the same length")
    count = max(0, min(number_of_samples, len(targets)))
    return np.asarray(features[:count]), np.asarray(targets[:count])


def show_house_price_samples(regression_model, test_features, test_values, number_of_samples=5):
    """Print predicted vs real house value for a few test houses."""
    # test_features must be prepared (e.g. scaled) the same way as in training.
    features, real_values = _first_samples(test_features, test_values, number_of_samples)
    if len(real_values) == 0:
        print("\nNo test samples to show.")
        return
    # The models predict in units of 100,000 dollars, so convert back to dollars.
    predicted_values = regression.predict_house_values(regression_model, features)

    print(f"\n{'Sample':<8}{'Real value':>14}{'Predicted':>14}{'Error':>14}")
    for index, (real, predicted) in enumerate(zip(real_values, predicted_values), start=1):
        print(f"{index:<8}{real:>14,.0f}{predicted:>14,.0f}{predicted - real:>+14,.0f}")


def show_genre_samples(predict_function, test_features, test_labels, genre_names,
                       number_of_samples=5):
    """Print predicted vs real genre for a few test songs.
    predict_function: takes features, returns label numbers (softmax / kmeans / dbscan)."""
    features, real_labels = _first_samples(test_features, test_labels, number_of_samples)
    if len(real_labels) == 0:
        print("\nNo test samples to show.")
        return
    predicted_labels = predict_function(features)

    print(f"\n{'Sample':<8}{'Real genre':<14}{'Predicted':<14}Correct")
    for index, (real, predicted) in enumerate(zip(real_labels, predicted_labels), start=1):
        correct = "yes" if real == predicted else "no"
        print(f"{index:<8}{genre_names[real]:<14}{genre_names[predicted]:<14}{correct}")
