"""Machine-learning algorithms implemented from scratch."""

from .classification_metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from .decision_tree import best_split, gini_impurity
from .decision_tree_classifier import DecisionTreeClassifier
from .decision_tree_regressor import DecisionTreeRegressor, best_regression_split
from .random_forest_classifier import RandomForestClassifier
from .random_forest_regressor import RandomForestRegressor
from .gaussian_naive_bayes import GaussianNB
from .knn import KNeighborsClassifier
from .kmeans import KMeans
from .pca import PCA
from .linear_regression import LinearRegression
from .logistic_regression import (
    LogisticRegression,
    binary_cross_entropy_with_logits,
    sigmoid,
)
from .metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from .standard_scaler import StandardScaler

__all__ = [
    "LinearRegression",
    "LogisticRegression",
    "KNeighborsClassifier",
    "KMeans",
    "PCA",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "GaussianNB",
    "StandardScaler",
    "sigmoid",
    "binary_cross_entropy_with_logits",
    "accuracy_score",
    "balanced_accuracy_score",
    "confusion_matrix",
    "precision_score",
    "recall_score",
    "f1_score",
    "mean_absolute_error",
    "mean_squared_error",
    "r2_score",
    "gini_impurity",
    "best_split",
    "best_regression_split",
]
