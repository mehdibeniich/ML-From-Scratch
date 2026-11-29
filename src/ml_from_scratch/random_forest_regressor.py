"""Random-forest regression built from decision trees and NumPy."""

import numpy as np

from .decision_tree_regressor import (
    DecisionTreeRegressor,
    _validate_prediction_features,
    _validate_regression_data,
)


class RandomForestRegressor:
    """Average a bootstrap ensemble of randomized regression trees.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of decision trees in the forest.
    max_depth : int or None, default=None
        Maximum depth passed to every tree.
    min_samples_split : int, default=2
        Minimum node size required for a split.
    max_features : None, str, int, or float, default=1.0
        Candidate features sampled at each split. None and 1.0 use all
        features; "sqrt", "log2", integers, and fractions are also supported.
    bootstrap : bool, default=True
        Whether each tree is trained on a sample drawn with replacement.
    random_state : int or None, default=None
        Seed controlling bootstrap draws and per-tree feature selection.
    """

    def __init__(
        self,
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        max_features=1.0,
        bootstrap=True,
        random_state=None,
    ):
        if (
            isinstance(n_estimators, (bool, np.bool_))
            or not isinstance(n_estimators, (int, np.integer))
            or n_estimators < 1
        ):
            raise ValueError("n_estimators must be a positive integer")
        if not isinstance(bootstrap, (bool, np.bool_)):
            raise ValueError("bootstrap must be a boolean")

        DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            max_features=max_features,
            random_state=random_state,
        )

        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.bootstrap = bool(bootstrap)
        self.random_state = None if random_state is None else int(random_state)

        self.estimators_ = None
        self.estimators_samples_ = None
        self.n_features_in_ = None
        self.feature_importances_ = None

    def fit(self, X, y):
        """Fit every tree and commit the forest state only after success."""
        features, targets = _validate_regression_data(X, y)
        if (
            isinstance(self.max_features, (int, np.integer))
            and not isinstance(self.max_features, (bool, np.bool_))
            and self.max_features > features.shape[1]
        ):
            raise ValueError("max_features cannot exceed the number of input features")

        rng = np.random.default_rng(self.random_state)
        estimators = []
        sample_indices_by_tree = []

        for _ in range(self.n_estimators):
            if self.bootstrap:
                sample_indices = rng.integers(
                    0, features.shape[0], size=features.shape[0]
                )
            else:
                sample_indices = np.arange(features.shape[0], dtype=int)

            tree_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            estimator = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                random_state=tree_seed,
            )
            estimator.fit(features[sample_indices], targets[sample_indices])
            estimators.append(estimator)
            sample_indices_by_tree.append(sample_indices)

        feature_importances = np.mean(
            np.vstack([tree.feature_importances_ for tree in estimators]), axis=0
        )
        importance_total = float(np.sum(feature_importances))
        if not np.isfinite(importance_total):
            raise FloatingPointError("feature importance calculation overflowed")
        if importance_total > 0.0:
            feature_importances /= importance_total

        self.estimators_ = estimators
        self.estimators_samples_ = sample_indices_by_tree
        self.n_features_in_ = features.shape[1]
        self.feature_importances_ = feature_importances
        return self

    def predict(self, X):
        """Average predictions from all fitted regression trees."""
        if self.estimators_ is None:
            raise RuntimeError("Call fit before predict")
        features = _validate_prediction_features(X, self.n_features_in_)
        predictions = np.mean(
            np.vstack([tree.predict(features) for tree in self.estimators_]),
            axis=0,
        )
        if not np.all(np.isfinite(predictions)):
            raise FloatingPointError("forest prediction produced non-finite values")
        return predictions
