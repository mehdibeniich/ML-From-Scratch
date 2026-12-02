"""Data splitting and cross-validation utilities implemented with NumPy."""

from copy import deepcopy
import inspect
from itertools import product
import math

import numpy as np

from .metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def _validate_random_state(random_state):
    if random_state is not None and (
        isinstance(random_state, (bool, np.bool_))
        or not isinstance(random_state, (int, np.integer))
        or random_state < 0
    ):
        raise ValueError("random_state must be a non-negative integer or None")
    return None if random_state is None else int(random_state)


def _validate_n_splits(n_splits):
    if (
        isinstance(n_splits, (bool, np.bool_))
        or not isinstance(n_splits, (int, np.integer))
        or n_splits < 2
    ):
        raise ValueError("n_splits must be an integer of at least 2")
    return int(n_splits)


def _validate_label_vector(y, name="y"):
    try:
        labels = np.asarray(y, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional label array") from exc

    if labels.ndim != 1 or labels.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")

    for label in labels:
        if label is None or not np.isscalar(label):
            raise ValueError(f"{name} must contain non-missing scalar labels")
        try:
            finite = np.isfinite(label)
        except TypeError:
            finite = True
        if np.ndim(finite) == 0 and not bool(finite):
            raise ValueError(f"{name} must not contain NaN or infinite labels")
        try:
            hash(label)
        except TypeError as exc:
            raise ValueError(f"{name} labels must be hashable scalar values") from exc

    return labels


def _validate_supervised_data(X, y):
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
        raise ValueError("X must be a non-empty two-dimensional array")
    if not np.all(np.isfinite(features)):
        raise ValueError("X must contain only finite values")

    labels = _validate_label_vector(y)
    if labels.size != features.shape[0]:
        raise ValueError("X and y must contain the same number of samples")
    raw_targets = np.asarray(y)
    targets = raw_targets if raw_targets.dtype.kind in "biuf" else labels
    return features, targets


def _class_groups(labels):
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(label, []).append(index)
    return list(groups.values())


def _allocate_stratified_test_counts(class_counts, n_test):
    """Allocate exact per-class test counts while keeping every class in both sets."""
    n_samples = int(np.sum(class_counts))
    n_classes = len(class_counts)
    if n_test < n_classes or n_samples - n_test < n_classes:
        raise ValueError(
            "stratified splitting requires at least one sample from every class "
            "in both the train and test sets"
        )
    if np.any(class_counts < 2):
        raise ValueError(
            "every class needs at least two samples for a stratified split"
        )

    ideal = class_counts.astype(float) * (n_test / n_samples)
    allocated = np.floor(ideal).astype(int)
    allocated = np.maximum(allocated, 1)
    allocated = np.minimum(allocated, class_counts - 1)

    while int(np.sum(allocated)) < n_test:
        eligible = np.flatnonzero(allocated < class_counts - 1)
        errors = ideal[eligible] - allocated[eligible]
        allocated[eligible[int(np.argmax(errors))]] += 1

    while int(np.sum(allocated)) > n_test:
        eligible = np.flatnonzero(allocated > 1)
        errors = allocated[eligible] - ideal[eligible]
        allocated[eligible[int(np.argmax(errors))]] -= 1

    return allocated


def train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=None,
    shuffle=True,
    stratify=None,
):
    """Split aligned feature rows and targets into train and test subsets.

    A floating-point test_size is a fraction in (0, 1) and is rounded up
    to the next whole sample. An integer test_size is an exact test count.
    When stratify is supplied, every class is represented in both subsets.
    Returned values are NumPy arrays in the order X_train, X_test, y_train,
    y_test.
    """
    features, targets = _validate_supervised_data(X, y)
    n_samples = features.shape[0]

    if isinstance(test_size, (bool, np.bool_)):
        raise ValueError("test_size must be a positive integer or a fraction in (0, 1)")
    if isinstance(test_size, (int, np.integer)):
        n_test = int(test_size)
    elif isinstance(test_size, (float, np.floating)):
        if not 0.0 < test_size < 1.0:
            raise ValueError("a fractional test_size must be in (0, 1)")
        n_test = int(math.ceil(n_samples * float(test_size)))
    else:
        raise ValueError("test_size must be a positive integer or a fraction in (0, 1)")

    if n_test < 1 or n_test >= n_samples:
        raise ValueError("test_size must leave at least one sample in each subset")
    if not isinstance(shuffle, (bool, np.bool_)):
        raise ValueError("shuffle must be a boolean")
    if not shuffle and random_state is not None:
        raise ValueError("random_state is only supported when shuffle=True")
    seed = _validate_random_state(random_state)

    if stratify is not None:
        if not shuffle:
            raise ValueError("stratified splitting requires shuffle=True")
        strat_labels = _validate_label_vector(stratify, name="stratify")
        if strat_labels.size != n_samples:
            raise ValueError("stratify must contain one label per sample")
        groups = _class_groups(strat_labels)
        class_counts = np.asarray([len(group) for group in groups], dtype=int)
        test_counts = _allocate_stratified_test_counts(class_counts, n_test)
        rng = np.random.default_rng(seed)
        train_indices = []
        test_indices = []
        for group, class_test_count in zip(groups, test_counts):
            indices = np.asarray(group, dtype=int)
            indices = rng.permutation(indices)
            test_indices.extend(indices[:class_test_count].tolist())
            train_indices.extend(indices[class_test_count:].tolist())
        train_indices = rng.permutation(np.asarray(train_indices, dtype=int))
        test_indices = rng.permutation(np.asarray(test_indices, dtype=int))
    else:
        indices = np.arange(n_samples)
        if shuffle:
            indices = np.random.default_rng(seed).permutation(indices)
        if shuffle:
            test_indices = indices[:n_test]
            train_indices = indices[n_test:]
        else:
            train_indices = indices[: n_samples - n_test]
            test_indices = indices[n_samples - n_test :]

    return (
        features[train_indices],
        features[test_indices],
        targets[train_indices],
        targets[test_indices],
    )


class KFold:
    """Generate consecutive or shuffled folds for cross-validation."""

    def __init__(self, n_splits=5, shuffle=False, random_state=None):
        self.n_splits = _validate_n_splits(n_splits)
        if not isinstance(shuffle, (bool, np.bool_)):
            raise ValueError("shuffle must be a boolean")
        if not shuffle and random_state is not None:
            raise ValueError("random_state is only supported when shuffle=True")
        self.shuffle = bool(shuffle)
        self.random_state = _validate_random_state(random_state)

    def get_n_splits(self, X=None, y=None):
        """Return the configured number of folds."""
        return self.n_splits

    def split(self, X, y=None):
        """Yield (train_indices, test_indices) pairs covering every sample once."""
        try:
            values = np.asarray(X)
        except (TypeError, ValueError) as exc:
            raise ValueError("X must be a rectangular array-like object") from exc
        if values.ndim < 1 or values.shape[0] == 0:
            raise ValueError("X must contain at least one sample")
        n_samples = values.shape[0]
        if self.n_splits > n_samples:
            raise ValueError("n_splits cannot exceed the number of samples")

        indices = np.arange(n_samples)
        if self.shuffle:
            indices = np.random.default_rng(self.random_state).permutation(indices)

        fold_sizes = np.full(self.n_splits, n_samples // self.n_splits, dtype=int)
        fold_sizes[: n_samples % self.n_splits] += 1
        current = 0
        for fold_size in fold_sizes:
            stop = current + int(fold_size)
            test_indices = indices[current:stop]
            train_indices = np.concatenate((indices[:current], indices[stop:]))
            yield train_indices, test_indices
            current = stop


class StratifiedKFold:
    """Generate folds that preserve the proportion of each class label."""

    def __init__(self, n_splits=5, shuffle=False, random_state=None):
        self.n_splits = _validate_n_splits(n_splits)
        if not isinstance(shuffle, (bool, np.bool_)):
            raise ValueError("shuffle must be a boolean")
        if not shuffle and random_state is not None:
            raise ValueError("random_state is only supported when shuffle=True")
        self.shuffle = bool(shuffle)
        self.random_state = _validate_random_state(random_state)

    def get_n_splits(self, X=None, y=None):
        """Return the configured number of folds."""
        return self.n_splits

    def split(self, X, y):
        """Yield train/test indices with every class represented in each test fold."""
        try:
            values = np.asarray(X)
        except (TypeError, ValueError) as exc:
            raise ValueError("X must be a rectangular array-like object") from exc
        if values.ndim < 1 or values.shape[0] == 0:
            raise ValueError("X must contain at least one sample")
        n_samples = values.shape[0]
        labels = _validate_label_vector(y)
        if labels.size != n_samples:
            raise ValueError("X and y must contain the same number of samples")

        groups = _class_groups(labels)
        if any(len(group) < self.n_splits for group in groups):
            raise ValueError(
                "each class must contain at least n_splits samples"
            )

        rng = np.random.default_rng(self.random_state)
        folds = [[] for _ in range(self.n_splits)]
        offset = 0
        for group in groups:
            indices = np.asarray(group, dtype=int)
            if self.shuffle:
                indices = rng.permutation(indices)
            assignments = (np.arange(indices.size) + offset) % self.n_splits
            for fold_index in range(self.n_splits):
                folds[fold_index].extend(
                    indices[assignments == fold_index].tolist()
                )
            offset = (offset + indices.size % self.n_splits) % self.n_splits

        all_indices = np.arange(n_samples)
        for fold in folds:
            test_indices = np.asarray(sorted(fold), dtype=int)
            mask = np.ones(n_samples, dtype=bool)
            mask[test_indices] = False
            yield all_indices[mask], test_indices


def _score_predictions(y_true, y_pred, scoring):
    if callable(scoring):
        result = scoring(y_true, y_pred)
    elif scoring == "accuracy":
        result = accuracy_score(y_true, y_pred)
    elif scoring in ("r2", "r2_score"):
        result = r2_score(y_true, y_pred)
    elif scoring in ("neg_mean_squared_error", "neg_mse"):
        result = -mean_squared_error(y_true, y_pred)
    elif scoring in ("neg_mean_absolute_error", "neg_mae"):
        result = -mean_absolute_error(y_true, y_pred)
    elif scoring == "mean_squared_error":
        result = mean_squared_error(y_true, y_pred)
    elif scoring == "mean_absolute_error":
        result = mean_absolute_error(y_true, y_pred)
    else:
        raise ValueError(
            "scoring must be a supported metric name or a callable "
            "with signature scoring(y_true, y_pred)"
        )

    score = np.asarray(result)
    if score.ndim != 0:
        raise ValueError("scoring must return a single numeric value")
    try:
        score = float(score)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("scoring must return a single numeric value") from exc
    if not np.isfinite(score):
        raise FloatingPointError("scoring produced a non-finite result")
    return score


def cross_val_score(estimator, X, y, cv=5, scoring="accuracy"):
    """Evaluate an estimator on each cross-validation test fold.

    Integer cv selects StratifiedKFold for accuracy scoring and KFold for
    regression or custom scoring. Pass an explicit splitter to control fold
    construction. The estimator is deep-copied for every fold, so its original
    fitted state is not modified.

    Supported scoring names are accuracy, r2, neg_mean_squared_error,
    neg_mean_absolute_error, mean_squared_error, and mean_absolute_error.
    A callable may instead accept (y_true, y_pred) and return one finite scalar.
    """
    features, targets = _validate_supervised_data(X, y)
    if not callable(getattr(estimator, "fit", None)) or not callable(
        getattr(estimator, "predict", None)
    ):
        raise ValueError("estimator must provide callable fit and predict methods")
    supported_scoring = {
        "accuracy",
        "r2",
        "r2_score",
        "neg_mean_squared_error",
        "neg_mse",
        "neg_mean_absolute_error",
        "neg_mae",
        "mean_squared_error",
        "mean_absolute_error",
    }
    if not callable(scoring) and scoring not in supported_scoring:
        raise ValueError(
            "scoring must be a supported metric name or a callable"
        )

    if isinstance(cv, (int, np.integer)) and not isinstance(cv, (bool, np.bool_)):
        if cv < 2:
            raise ValueError("cv must be an integer of at least 2 or a splitter")
        if scoring == "accuracy":
            splitter = StratifiedKFold(n_splits=int(cv))
        else:
            splitter = KFold(n_splits=int(cv))
    elif callable(getattr(cv, "split", None)):
        splitter = cv
    else:
        raise ValueError("cv must be an integer or an object with a split method")

    scores = []
    for fold_number, (train_indices, test_indices) in enumerate(
        splitter.split(features, targets), start=1
    ):
        raw_train_indices = np.asarray(train_indices)
        raw_test_indices = np.asarray(test_indices)
        if not np.issubdtype(raw_train_indices.dtype, np.integer) or not np.issubdtype(
            raw_test_indices.dtype, np.integer
        ):
            raise ValueError(f"fold {fold_number} indices must be integers")
        train_indices = raw_train_indices.astype(int, copy=False)
        test_indices = raw_test_indices.astype(int, copy=False)
        for name, indices in (("train", train_indices), ("test", test_indices)):
            if (
                indices.ndim != 1
                or indices.size == 0
                or np.any(indices < 0)
                or np.any(indices >= features.shape[0])
                or np.unique(indices).size != indices.size
            ):
                raise ValueError(f"fold {fold_number} has invalid {name} indices")
        if np.intersect1d(train_indices, test_indices).size:
            raise ValueError(f"fold {fold_number} train and test indices overlap")

        fold_estimator = deepcopy(estimator)
        fold_estimator.fit(features[train_indices], targets[train_indices])
        predictions = fold_estimator.predict(features[test_indices])
        scores.append(
            _score_predictions(targets[test_indices], predictions, scoring)
        )

    if not scores:
        raise ValueError("cross-validation splitter did not produce any folds")
    return np.asarray(scores, dtype=float)



def _get_estimator_params(estimator, deep=True):
    """Read constructor parameters from an estimator or its get_params API."""
    getter = getattr(estimator, "get_params", None)
    if callable(getter):
        try:
            parameters = getter(deep=deep)
        except TypeError:
            parameters = getter()
        if not isinstance(parameters, dict):
            raise ValueError("estimator.get_params() must return a dictionary")
        return dict(parameters)

    try:
        signature = inspect.signature(type(estimator).__init__)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "estimator parameters must be inspectable or exposed by get_params"
        ) from exc

    parameters = {}
    for name, parameter in signature.parameters.items():
        if name == "self" or parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if hasattr(estimator, name):
            parameters[name] = getattr(estimator, name)
    return parameters


def _clone_estimator_with_params(estimator, parameters):
    """Create a fresh estimator configured with one parameter combination."""
    available = _get_estimator_params(estimator, deep=True)
    unknown = set(parameters) - set(available)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unknown estimator parameter(s): {names}")

    setter = getattr(estimator, "set_params", None)
    if callable(setter):
        candidate = deepcopy(estimator)
        candidate.set_params(**parameters)
        return candidate

    constructor_parameters = _get_estimator_params(estimator, deep=False)
    constructor_parameters.update(parameters)
    try:
        return type(estimator)(**constructor_parameters)
    except (TypeError, ValueError) as exc:
        raise ValueError("could not construct estimator with requested parameters") from exc


def _build_parameter_candidates(estimator, param_grid):
    """Validate a parameter grid and return its Cartesian product."""
    if not isinstance(param_grid, dict) or not param_grid:
        raise ValueError("param_grid must be a non-empty dictionary")

    available = _get_estimator_params(estimator, deep=True)
    names = list(param_grid)
    choices = []
    for name, values in param_grid.items():
        if not isinstance(name, str) or name not in available:
            raise ValueError(f"unknown estimator parameter: {name!r}")
        if isinstance(values, (str, bytes)) or not isinstance(
            values, (list, tuple, np.ndarray)
        ):
            raise ValueError(
                f"values for parameter {name!r} must be a list, tuple, or array"
            )
        if isinstance(values, np.ndarray) and values.ndim == 0:
            raise ValueError(f"values for parameter {name!r} cannot be scalar")
        parameter_values = list(values)
        if not parameter_values:
            raise ValueError(f"values for parameter {name!r} cannot be empty")
        choices.append(parameter_values)

    return [
        dict(zip(names, combination))
        for combination in product(*choices)
    ]


class _FixedSplitter:
    """Replay one materialized set of folds for every candidate estimator."""

    def __init__(self, splits):
        self._splits = tuple(
            (np.asarray(train).copy(), np.asarray(test).copy())
            for train, test in splits
        )

    def split(self, X, y=None):
        for train_indices, test_indices in self._splits:
            yield train_indices.copy(), test_indices.copy()


def _materialize_cv(cv, scoring, features, targets):
    """Create folds once so every parameter candidate sees identical splits."""
    if isinstance(cv, (int, np.integer)) and not isinstance(
        cv, (bool, np.bool_)
    ):
        if cv < 2:
            raise ValueError("cv must be an integer of at least 2 or a splitter")
        splitter = (
            StratifiedKFold(n_splits=int(cv))
            if scoring == "accuracy"
            else KFold(n_splits=int(cv))
        )
    elif callable(getattr(cv, "split", None)):
        splitter = cv
    else:
        raise ValueError("cv must be an integer or an object with a split method")

    try:
        splits = list(splitter.split(features, targets))
    except (TypeError, ValueError) as exc:
        raise ValueError("cv splitter could not generate valid folds") from exc
    if not splits:
        raise ValueError("cv splitter did not produce any folds")
    return _FixedSplitter(splits), len(splits)


class GridSearchCV:
    """Exhaustively select estimator parameters using cross-validation.

    Parameters
    ----------
    estimator : object
        An estimator implementing fit(X, y) and predict(X). Its constructor
        parameters are discovered from __init__ attributes, or through
        get_params(deep=True). Nested Pipeline parameters use step__parameter.
    param_grid : dict
        Mapping of parameter names to non-empty lists, tuples, or arrays of
        candidate values. Every Cartesian-product combination is evaluated.
    cv : int or splitter, default=5
        Number of folds, or an object implementing split(X, y). Folds are
        materialized once so all candidates are compared on identical samples.
    scoring : str or callable, default="accuracy"
        Scoring policy accepted by cross_val_score. Positive MSE and MAE are
        minimized; other built-in scores and custom scorers are maximized.
    refit : bool, default=True
        Refit the best candidate on all training data after cross-validation.

    Notes
    -----
    This implementation is exhaustive and sequential. It does not perform
    parallel evaluation, randomized search, nested cross-validation, or
    automatic parameter inference for estimators without inspectable
    constructor parameters or a get_params API.
    """

    def __init__(
        self,
        estimator,
        param_grid,
        cv=5,
        scoring="accuracy",
        refit=True,
    ):
        if not callable(getattr(estimator, "fit", None)) or not callable(
            getattr(estimator, "predict", None)
        ):
            raise ValueError("estimator must provide callable fit and predict methods")
        if not isinstance(refit, (bool, np.bool_)):
            raise ValueError("refit must be a boolean")

        self.estimator = estimator
        self.param_grid = deepcopy(param_grid)
        self.cv = cv
        self.scoring = scoring
        self.refit = bool(refit)

        _build_parameter_candidates(self.estimator, self.param_grid)

        self.cv_results_ = None
        self.best_params_ = None
        self.best_score_ = None
        self.best_index_ = None
        self.best_estimator_ = None
        self.n_splits_ = None
        self._is_fitted = False

    def fit(self, X, y):
        """Evaluate every parameter combination and optionally refit the best."""
        features, targets = _validate_supervised_data(X, y)
        candidates = _build_parameter_candidates(self.estimator, self.param_grid)
        fixed_splitter, n_splits = _materialize_cv(
            self.cv, self.scoring, features, targets
        )

        candidate_scores = []
        for parameters in candidates:
            candidate = _clone_estimator_with_params(self.estimator, parameters)
            scores = cross_val_score(
                candidate,
                features,
                targets,
                cv=fixed_splitter,
                scoring=self.scoring,
            )
            if scores.size != n_splits:
                raise ValueError(
                    "cross-validation returned an unexpected number of fold scores"
                )
            candidate_scores.append(scores)

        score_matrix = np.vstack(candidate_scores)
        mean_scores = np.mean(score_matrix, axis=1)
        std_scores = np.std(score_matrix, axis=1)
        minimize_score = self.scoring in (
            "mean_squared_error",
            "mean_absolute_error",
        )
        best_index = int(
            np.argmin(mean_scores) if minimize_score else np.argmax(mean_scores)
        )

        ranking_values = mean_scores if minimize_score else -mean_scores
        ranking_order = np.argsort(ranking_values, kind="stable")
        ranks = np.empty(len(candidates), dtype=int)
        ranks[ranking_order] = np.arange(1, len(candidates) + 1)

        best_parameters = deepcopy(candidates[best_index])
        best_estimator = None
        if self.refit:
            best_estimator = _clone_estimator_with_params(
                self.estimator, best_parameters
            )
            best_estimator.fit(features, targets)

        results = {
            "params": deepcopy(candidates),
            "mean_test_score": mean_scores.copy(),
            "std_test_score": std_scores.copy(),
            "rank_test_score": ranks,
        }
        for fold_index in range(n_splits):
            results[f"split{fold_index}_test_score"] = score_matrix[
                :, fold_index
            ].copy()

        # Commit fitted search state only after evaluation and optional refit succeed.
        self.cv_results_ = results
        self.best_params_ = best_parameters
        self.best_score_ = float(mean_scores[best_index])
        self.best_index_ = best_index
        self.best_estimator_ = best_estimator
        self.n_splits_ = n_splits
        self._is_fitted = True
        return self

    def _get_best_estimator(self):
        if not self._is_fitted:
            raise RuntimeError("Call fit before prediction")
        if self.best_estimator_ is None:
            raise RuntimeError("prediction requires refit=True")
        return self.best_estimator_

    def predict(self, X):
        """Predict with the best estimator refitted on all training data."""
        return self._get_best_estimator().predict(X)

    def predict_proba(self, X):
        """Delegate probability prediction when the best estimator supports it."""
        estimator = self._get_best_estimator()
        method = getattr(estimator, "predict_proba", None)
        if not callable(method):
            raise AttributeError("the best estimator does not provide predict_proba")
        return method(X)
