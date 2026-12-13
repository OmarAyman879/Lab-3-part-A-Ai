"""main.py."""
import load, split, metrics, regression, softmax, clustering, inference


def run_regression_part():
    """Load -> split -> train (batch / SGD, with / without L1) -> report MSE and R2."""
    pass


def run_softmax_part():
    """Load -> split -> scale -> train softmax -> report metrics."""
    pass


def run_clustering_part():
    """PCA -> K-Means / DBSCAN classifiers -> tune on validation -> test once."""
    pass


if __name__ == "__main__":
    run_regression_part()
    run_softmax_part()
    run_clustering_part()