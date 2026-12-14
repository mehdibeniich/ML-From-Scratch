"""Regression decision trees implemented with NumPy."""

import numpy as np


def _validate_regression_data(X, y):
    """Return finite real-valued features and one-dimensional targets."""
    try:
        raw_features = np.asarray(X)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a rectangular numeric array") from exc
    if np.iscomplexobj(raw_features):
        raise ValueError("X must contain real-valued features")
    try:
        features = np.asarray(X, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("X must contain numeric features") from exc

    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array")
    if not np.all(np.isfinite(features)):
        raise ValueError("X must contain only finite values")

    try:
        raw_targets = np.asarray(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must be a one-dimensional numeric array") from exc
    if np.iscomplexobj(raw_targets):
        raise ValueError("y must contain real-valued targets")
    try:
        targets = np.asarray(y, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("y must contain numeric targets") from exc

    if targets.ndim != 1:
        raise ValueError("y must be a 1D array")
    if targets.size != features.shape[0]:
        raise ValueError("X and y must contain the same number of samples")
    if not np.all(np.isfinite(targets)):
        raise ValueError("y must contain only finite values")
    return features, targets


def _validate_prediction_features(X, n_features):
    """Validate prediction features and accept a single one-dimensional row."""
    try:
        raw_features = np.asarray(X)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a rectangular numeric array") from exc
    if np.iscomplexobj(raw_features):
        raise ValueError("X must contain real-valued features")
    try:
        features = np.asarray(X, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("X must contain numeric features") from exc

    if features.ndim == 1:
        features = features.reshape(1, -1)
    if features.ndim != 2 or features.shape[1] != n_features:
        raise ValueError("X must be 2D with the same number of features used in fit")
    if features.shape[0] == 0:
        raise ValueError("X must contain at least one sample")
    if not np.all(np.isfinite(features)):
        raise ValueError("X must contain only finite values")
    return features


def _mean_squared_deviation(values):
    """Compute a stable population variance using extended precision."""
    values = np.asarray(values, dtype=np.longdouble)
    centered = values - np.mean(values, dtype=np.longdouble)
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.mean(centered * centered, dtype=np.longdouble)
    if not np.isfinite(result) or result > np.finfo(float).max:
        raise FloatingPointError("regression variance is not representable as a finite float")
    return float(result)


def best_regression_split(X, y, feature_indices=None):
    """Find the split with minimum weighted child mean-squared error.

    Returns (feature_index, threshold, weighted_child_mse), or None when no
    feature threshold improves the parent node's mean-squared error. Ties are
    resolved by the lowest feature index and then the lowest threshold.
    """
    features, targets = _validate_regression_data(X, y)
    if feature_indices is None:
        selected_features = np.arange(features.shape[1])
    else:
        selected_features = np.asarray(feature_indices)
        if (
            selected_features.ndim != 1
            or selected_features.size == 0
            or not np.issubdtype(selected_features.dtype, np.integer)
            or np.any(selected_features < 0)
            or np.any(selected_features >= features.shape[1])
            or np.unique(selected_features).size != selected_features.size
        ):
            raise ValueError("feature_indices must be unique valid feature indices")
        selected_features = np.sort(selected_features)

    # Center once before prefix-sum calculations to reduce cancellation when
    # targets have a large offset but comparatively small variation.
    centered = np.asarray(targets, dtype=np.longdouble)
    centered -= np.mean(centered, dtype=np.longdouble)
    with np.errstate(over="ignore", invalid="ignore"):
        parent_sse = np.sum(centered * centered, dtype=np.longdouble)
        parent_mse = parent_sse / targets.size
    if not np.isfinite(parent_mse) or parent_mse > np.finfo(float).max:
        raise FloatingPointError("regression variance is not representable as a finite float")
    best_impurity = float(parent_mse)
    if best_impurity == 0.0:
        return None

    best = None
    for feature_index in selected_features:
        values = features[:, feature_index]
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        sorted_targets = centered[order]
        with np.errstate(over="ignore", invalid="ignore"):
            prefix_sum = np.cumsum(sorted_targets, dtype=np.longdouble)
            prefix_squared_sum = np.cumsum(
                sorted_targets * sorted_targets, dtype=np.longdouble
            )
        total_sum = prefix_sum[-1]
        total_squared_sum = prefix_squared_sum[-1]
        boundaries = np.flatnonzero(sorted_values[:-1] < sorted_values[1:]) + 1

        for split_position in boundaries:
            left_sum = prefix_sum[split_position - 1]
            left_squared_sum = prefix_squared_sum[split_position - 1]
            right_sum = total_sum - left_sum
            right_squared_sum = total_squared_sum - left_squared_sum

            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                left_sse = left_squared_sum - left_sum * left_sum / split_position
                right_count = targets.size - split_position
                right_sse = (
                    right_squared_sum - right_sum * right_sum / right_count
                )
                child_mse = (max(np.longdouble(0.0), left_sse)
                             + max(np.longdouble(0.0), right_sse)) / targets.size

            if not np.isfinite(child_mse) or child_mse > np.finfo(float).max:
                raise FloatingPointError("split evaluation produced a non-finite result")
            child_mse = float(child_mse)
            if child_mse < best_impurity:
                left_value = sorted_values[split_position - 1]
                right_value = sorted_values[split_position]
                threshold = left_value / 2.0 + right_value / 2.0
                # Adjacent floating-point values may have no representable
                # midpoint. The left endpoint still separates <= from >.
                if not left_value < threshold < right_value:
                    threshold = left_value
                best = (int(feature_index), float(threshold), child_mse)
                best_impurity = child_mse

    return best


class DecisionTreeRegressor:
    """A recursive regression tree that minimizes squared prediction error.

    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum number of splits from the root. None grows until no improving
        split remains. A value of 0 creates a single mean-valued leaf.
    min_samples_split : int, default=2
        Minimum number of samples required to consider a node for splitting.
    max_features : None, str, int, or float, default=None
        Candidate features sampled at each split. Supports "sqrt", "log2", a
        positive integer, a fraction in (0, 1], or None for all features.
    random_state : int or None, default=None
        Non-negative seed for reproducible candidate-feature sampling.
    """

    def __init__(
        self, max_depth=None, min_samples_split=2, max_features=None,
        random_state=None
    ):
        if max_depth is not None and (
            isinstance(max_depth, (bool, np.bool_))
            or not isinstance(max_depth, (int, np.integer))
            or max_depth < 0
        ):
            raise ValueError("max_depth must be a non-negative integer or None")
        if (
            isinstance(min_samples_split, (bool, np.bool_))
            or not isinstance(min_samples_split, (int, np.integer))
            or min_samples_split < 2
        ):
            raise ValueError("min_samples_split must be an integer of at least 2")
        if max_features is not None and not (
            (isinstance(max_features, str) and max_features in ("sqrt", "log2"))
            or (
                isinstance(max_features, (int, np.integer))
                and not isinstance(max_features, (bool, np.bool_))
                and max_features >= 1
            )
            or (
                isinstance(max_features, (float, np.floating))
                and 0.0 < max_features <= 1.0
            )
        ):
            raise ValueError(
                "max_features must be None, sqrt/log2, a positive integer, or a fraction in (0, 1]"
            )
        if random_state is not None and (
            isinstance(random_state, (bool, np.bool_))
            or not isinstance(random_state, (int, np.integer))
            or random_state < 0
        ):
            raise ValueError("random_state must be a non-negative integer or None")

        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.random_state = None if random_state is None else int(random_state)
        self.tree_ = None
        self.n_features_in_ = None
        self.feature_importances_ = None

    def _n_candidate_features(self, n_features):
        if self.max_features is None:
            return n_features
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(self.max_features, (int, np.integer)):
            return int(self.max_features)
        return max(1, int(self.max_features * n_features))

    def fit(self, X, y):
        """Build the regression tree and return self."""
        features, targets = _validate_regression_data(X, y)
        if (
            isinstance(self.max_features, (int, np.integer))
            and not isinstance(self.max_features, (bool, np.bool_))
            and self.max_features > features.shape[1]
        ):
            raise ValueError("max_features cannot exceed the number of input features")

        rng = np.random.default_rng(self.random_state)
        feature_importances = np.zeros(features.shape[1], dtype=float)
        n_training_samples = features.shape[0]

        def build_node(sample_indices, depth):
            node_targets = targets[sample_indices]
            prediction = float(np.mean(node_targets, dtype=np.longdouble))
            leaf = {"prediction": prediction}

            if (
                np.all(node_targets == node_targets[0])
                or sample_indices.size < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)
            ):
                return leaf

            n_selected = self._n_candidate_features(features.shape[1])
            selected_features = rng.choice(
                features.shape[1], size=n_selected, replace=False
            )
            split = best_regression_split(
                features[sample_indices],
                node_targets,
                feature_indices=selected_features,
            )
            if split is None:
                return leaf

            feature_index, threshold, child_mse = split
            left_mask = features[sample_indices, feature_index] <= threshold
            if not np.any(left_mask) or np.all(left_mask):
                return leaf

            parent_mse = _mean_squared_deviation(node_targets)
            decrease = max(0.0, parent_mse - child_mse)
            feature_importances[feature_index] += (
                sample_indices.size / n_training_samples
            ) * decrease

            return {
                "feature_index": feature_index,
                "threshold": threshold,
                "left": build_node(sample_indices[left_mask], depth + 1),
                "right": build_node(sample_indices[~left_mask], depth + 1),
            }

        tree = build_node(np.arange(features.shape[0]), 0)
        total_importance = float(np.sum(feature_importances))
        if not np.isfinite(total_importance):
            raise FloatingPointError("feature importance calculation overflowed")
        if total_importance > 0.0:
            feature_importances /= total_importance

        # Preserve a previous fit if validation, split search, or tree building fails.
        self.tree_ = tree
        self.n_features_in_ = features.shape[1]
        self.feature_importances_ = feature_importances
        return self

    def predict(self, X):
        """Predict the mean target value stored in each reached leaf."""
        if self.tree_ is None:
            raise RuntimeError("Call fit before predict")
        features = _validate_prediction_features(X, self.n_features_in_)
        predictions = []

        for sample in features:
            node = self.tree_
            while "prediction" not in node:
                if sample[node["feature_index"]] <= node["threshold"]:
                    node = node["left"]
                else:
                    node = node["right"]
            predictions.append(node["prediction"])

        predictions = np.asarray(predictions, dtype=float)
        if not np.all(np.isfinite(predictions)):
            raise FloatingPointError("prediction produced non-finite values")
        return predictions
