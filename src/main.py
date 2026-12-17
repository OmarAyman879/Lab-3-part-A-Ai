"""main.py - Runs the whole lab in order.

Usage:
    python main.py                 -> run everything
    python main.py regression      -> only Problem 1
    python main.py softmax         -> only softmax (Problem 2)
    python main.py clustering      -> only K-Means / DBSCAN (Problem 2)
(you can write more than one word, e.g.  python main.py softmax clustering)
"""
import os
import sys
import numpy as np
import pandas as pd

import load
import split
import metrics
import regression
import softmax
import clustering
import inference

# ----- Settings (change these to match your files) -----
# The folder that contains main.py (so paths work no matter where you run the program from)
CODE_FOLDER = os.path.dirname(os.path.abspath(__file__))

# Possible places of the data files. The first folder that contains the CSV files is used.
DATA_FOLDER_OPTIONS = [
    os.path.join(CODE_FOLDER, "data"),           # a "data" folder inside the code folder
    os.path.join(CODE_FOLDER, "..", "data"),     # a "data" folder next to the code folder 
    CODE_FOLDER,                         # the CSV files next to main.py
]


def find_data_folder():
    for folder_path in DATA_FOLDER_OPTIONS:
        if os.path.exists(os.path.join(folder_path, "California_Houses.csv")):
            return folder_path
    raise FileNotFoundError("California_Houses.csv was not found. Put the data files in a "
                            "'data' folder next to main.py, or edit DATA_FOLDER_OPTIONS in main.py.")


DATA_FOLDER = find_data_folder()
CALIFORNIA_CSV_PATH = os.path.join(DATA_FOLDER, "California_Houses.csv")
GTZAN_CSV_PATH = os.path.join(DATA_FOLDER, "features_30_sec.csv")
RESULTS_FOLDER = os.path.join(CODE_FOLDER, "results")

L1_STRENGTH_OPTIONS = [0.0001, 0.001, 0.01, 0.1]
SOFTMAX_C_OPTIONS = [0.001, 0.01, 0.1, 1, 10, 100]

PCA_COMPONENT_OPTIONS = [5, 10, 20, 30, 40]
KMEANS_CLUSTER_OPTIONS = [10, 15, 20, 30, 40]
DBSCAN_EPSILON_OPTIONS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
DBSCAN_MIN_SAMPLES_OPTIONS = [3, 5, 10]


# ====================================================================
# Problem 1: Regression
# ====================================================================
def run_regression_part():
    print("\n===== Problem 1: Regression (California houses) =====")
    house_features, house_values = load.load_california_housing(CALIFORNIA_CSV_PATH)
    print("Features used:", list(house_features.columns))

    (train_features, validation_features, test_features,
     train_values, validation_values, test_values) = split.split_randomly(house_features, house_values)
    print(f"Split sizes -> train: {len(train_values)}, validation: {len(validation_values)}, test: {len(test_values)}")

    scaled_train, scaled_validation, scaled_test = split.scale_features(
        train_features, validation_features, test_features)

    # Each entry: name -> (fitted model, l1 strength used)
    trained_models = {}

    # Reference models (closed-form solutions)
    trained_models["Linear Regression (closed form)"] = (
        regression.train_linear_regression(scaled_train, train_values), 0.0)

    best_lasso_strength = regression.tune_l1_strength(
        scaled_train, train_values, scaled_validation, validation_values, L1_STRENGTH_OPTIONS,
        lambda features, values, l1: regression.train_lasso_regression(features, values, l1))
    trained_models["Lasso (L1, closed form solver)"] = (
        regression.train_lasso_regression(scaled_train, train_values, best_lasso_strength), best_lasso_strength)

    # Batch gradient descent
    trained_models["Batch GD, no L1"] = (
        regression.train_batch_gradient_descent(scaled_train, train_values, l1_strength=0.0), 0.0)
    best_batch_strength = regression.tune_l1_strength(
        scaled_train, train_values, scaled_validation, validation_values, L1_STRENGTH_OPTIONS,
        lambda features, values, l1: regression.train_batch_gradient_descent(features, values, l1_strength=l1))
    trained_models["Batch GD + L1"] = (
        regression.train_batch_gradient_descent(scaled_train, train_values, l1_strength=best_batch_strength),
        best_batch_strength)

    # Stochastic gradient descent
    trained_models["Stochastic GD, no L1"] = (
        regression.train_stochastic_gradient_descent(scaled_train, train_values, l1_strength=0.0), 0.0)
    best_stochastic_strength = regression.tune_l1_strength(
        scaled_train, train_values, scaled_validation, validation_values, L1_STRENGTH_OPTIONS,
        lambda features, values, l1: regression.train_stochastic_gradient_descent(features, values, l1_strength=l1))
    trained_models["Stochastic GD + L1"] = (
        regression.train_stochastic_gradient_descent(scaled_train, train_values, l1_strength=best_stochastic_strength),
        best_stochastic_strength)

    # Evaluate every model on validation and test sets
    result_rows = []
    best_model_name = None
    lowest_validation_error = float("inf")
    for model_name, (model, l1_strength) in trained_models.items():
        validation_error, validation_r2 = regression.evaluate_regression_model(model, scaled_validation, validation_values)
        test_error, test_r2 = regression.evaluate_regression_model(model, scaled_test, test_values)
        result_rows.append({"Model": model_name, "L1 strength": l1_strength,
                            "Validation MSE": validation_error, "Validation R2": validation_r2,
                            "Test MSE": test_error, "Test R2": test_r2})
        if validation_error < lowest_validation_error:
            lowest_validation_error = validation_error
            best_model_name = model_name

    results_table = pd.DataFrame(result_rows)
    print(results_table.to_string(index=False, formatters={
        "Validation MSE": "{:,.0f}".format, "Test MSE": "{:,.0f}".format,
        "Validation R2": "{:.4f}".format, "Test R2": "{:.4f}".format}))
    results_table.to_csv(os.path.join(RESULTS_FOLDER, "regression_results.csv"), index=False)

    # Sample inference for the report (best model chosen by validation MSE)
    print(f"\nSample inference with the best model on validation data: {best_model_name}")
    best_model = trained_models[best_model_name][0]
    inference.show_house_price_samples(best_model, scaled_test, test_values, number_of_samples=5)


# ====================================================================
# Problem 2: Data preparation shared by softmax and clustering
# ====================================================================
def prepare_genre_data():
    """Load GTZAN, do ONE stratified split and scale (the same split is used by all models)."""
    audio_features, genre_names = load.load_gtzan_features(GTZAN_CSV_PATH)
    genre_numbers, genre_list = load.encode_genre_labels(genre_names)

    (train_features, validation_features, test_features,
     train_labels, validation_labels, test_labels) = split.split_stratified(audio_features, genre_numbers)
    print(f"Split sizes -> train: {len(train_labels)}, validation: {len(validation_labels)}, test: {len(test_labels)}")

    scaled_train, scaled_validation, scaled_test = split.scale_features(
        train_features, validation_features, test_features)

    return {"genre_list": genre_list,
            "scaled_train": scaled_train, "scaled_validation": scaled_validation, "scaled_test": scaled_test,
            "train_labels": train_labels, "validation_labels": validation_labels, "test_labels": test_labels}


# ====================================================================
# Problem 2: Softmax regression
# ====================================================================
def run_softmax_part(genre_data):
    print("\n===== Problem 2: Softmax regression (GTZAN) =====")
    genre_list = genre_data["genre_list"]

    best_c = softmax.tune_softmax(genre_data["scaled_train"], genre_data["train_labels"],
                                  genre_data["scaled_validation"], genre_data["validation_labels"],
                                  SOFTMAX_C_OPTIONS)
    print("Best C (chosen on validation):", best_c)

    softmax_model = softmax.train_softmax(genre_data["scaled_train"], genre_data["train_labels"], best_c)

    validation_predictions = softmax.predict_labels(softmax_model, genre_data["scaled_validation"])
    validation_report = metrics.evaluate_classification(genre_data["validation_labels"], validation_predictions)
    print(f"Validation accuracy: {validation_report['accuracy']:.4f}")

    test_predictions = softmax.predict_labels(softmax_model, genre_data["scaled_test"])
    test_report = metrics.evaluate_classification(genre_data["test_labels"], test_predictions)
    print("\nTest results:")
    metrics.print_classification_report(test_report, genre_list)

    print("\nSample inference (softmax):")
    inference.show_genre_samples(lambda features: softmax.predict_labels(softmax_model, features),
                                 genre_data["scaled_test"], genre_data["test_labels"], genre_list,
                                 number_of_samples=5)
    return test_report


# ====================================================================
# Problem 2: Clustering used as a classifier
# ====================================================================
def run_clustering_part(genre_data):
    print("\n===== Problem 2: Clustering as classifier (K-Means and DBSCAN) =====")
    genre_list = genre_data["genre_list"]
    scaled_train = genre_data["scaled_train"]
    scaled_validation = genre_data["scaled_validation"]
    scaled_test = genre_data["scaled_test"]
    train_labels = genre_data["train_labels"]
    validation_labels = genre_data["validation_labels"]
    test_labels = genre_data["test_labels"]

    # ----- K-Means -----
    best_components, best_cluster_count = clustering.tune_kmeans(
        scaled_train, train_labels, scaled_validation, validation_labels,
        PCA_COMPONENT_OPTIONS, KMEANS_CLUSTER_OPTIONS)
    print(f"K-Means best parameters: PCA components = {best_components}, clusters = {best_cluster_count}")

    reduced_train, _, reduced_test = clustering.reduce_with_pca(
        scaled_train, scaled_validation, scaled_test, best_components)
    kmeans_test_predictions = clustering.run_kmeans_classifier(
        reduced_train, train_labels, reduced_test, best_cluster_count)
    kmeans_report = metrics.evaluate_classification(test_labels, kmeans_test_predictions)
    print("\nK-Means test results:")
    metrics.print_classification_report(kmeans_report, genre_list)

    # ----- DBSCAN -----
    best_components, best_epsilon, best_min_samples = clustering.tune_dbscan(
        scaled_train, train_labels, scaled_validation, validation_labels,
        PCA_COMPONENT_OPTIONS, DBSCAN_EPSILON_OPTIONS, DBSCAN_MIN_SAMPLES_OPTIONS)
    print(f"\nDBSCAN best parameters: PCA components = {best_components}, "
          f"epsilon = {best_epsilon}, min_samples = {best_min_samples}")

    reduced_train, _, reduced_test = clustering.reduce_with_pca(
        scaled_train, scaled_validation, scaled_test, best_components)
    dbscan_test_predictions = clustering.run_dbscan_classifier(
        reduced_train, train_labels, reduced_test, best_epsilon, best_min_samples)
    dbscan_report = metrics.evaluate_classification(test_labels, dbscan_test_predictions)
    print("\nDBSCAN test results:")
    metrics.print_classification_report(dbscan_report, genre_list)

    return {"K-Means": kmeans_report, "DBSCAN": dbscan_report}


# ====================================================================
# Final comparison table: softmax vs K-Means vs DBSCAN
# ====================================================================
def print_classification_comparison(all_reports):
    rows = []
    for model_name, report in all_reports.items():
        rows.append({"Model": model_name, "Accuracy": report["accuracy"], "Precision": report["precision"],
                     "Recall": report["recall"], "F-score": report["f_score"]})
    comparison_table = pd.DataFrame(rows)
    print("\n===== Test-set comparison of all classifiers =====")
    print(comparison_table.to_string(index=False, float_format="{:.4f}".format))
    comparison_table.to_csv(os.path.join(RESULTS_FOLDER, "classification_comparison.csv"), index=False)


def main():
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    requested_parts = [word.lower() for word in sys.argv[1:]]
    if len(requested_parts) == 0:
        requested_parts = ["regression", "softmax", "clustering"]

    if "regression" in requested_parts:
        run_regression_part()

    all_reports = {}
    if "softmax" in requested_parts or "clustering" in requested_parts:
        print("\n===== Loading GTZAN and splitting (shared by all classifiers) =====")
        genre_data = prepare_genre_data()

        if "softmax" in requested_parts:
            all_reports["Softmax regression"] = run_softmax_part(genre_data)
        if "clustering" in requested_parts:
            all_reports.update(run_clustering_part(genre_data))

    if len(all_reports) > 1:
        print_classification_comparison(all_reports)


if __name__ == "__main__":
    main()