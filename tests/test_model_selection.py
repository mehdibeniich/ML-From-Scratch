import unittest

import numpy as np

from ml_from_scratch.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)


class MeanRegressor:
    def __init__(self):
        self.mean_ = None

    def fit(self, X, y):
        self.mean_ = float(np.mean(np.asarray(y, dtype=float)))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_, dtype=float)


class MajorityClassifier:
    def __init__(self):
        self.label_ = None

    def fit(self, X, y):
        labels, counts = np.unique(np.asarray(y, dtype=object), return_counts=True)
        self.label_ = labels[np.argmax(counts)]
        return self

    def predict(self, X):
        return np.full(len(X), self.label_, dtype=object)


class TestTrainTestSplit(unittest.TestCase):
    def setUp(self):
        self.X = np.arange(40, dtype=float).reshape(20, 2)
        self.y = np.array(["a"] * 12 + ["b"] * 8, dtype=object)

    def test_fractional_test_size_rounds_up_and_is_reproducible(self):
        first = train_test_split(
            self.X, self.y, test_size=0.23, random_state=7
        )
        second = train_test_split(
            self.X, self.y, test_size=0.23, random_state=7
        )
        self.assertEqual(first[1].shape[0], 5)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)

    def test_integer_test_size_is_exact(self):
        result = train_test_split(self.X, self.y, test_size=6, random_state=2)
        self.assertEqual(result[0].shape, (14, 2))
        self.assertEqual(result[1].shape, (6, 2))
        self.assertEqual(result[2].shape, (14,))
        self.assertEqual(result[3].shape, (6,))

    def test_train_and_test_indices_are_disjoint_and_cover_all_samples(self):
        X_train, X_test, _, _ = train_test_split(
            self.X, self.y, test_size=7, random_state=4
        )
        observed = np.concatenate((X_train[:, 0], X_test[:, 0]))
        np.testing.assert_array_equal(np.sort(observed), self.X[:, 0])

    def test_shuffle_false_preserves_original_order(self):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=4, shuffle=False
        )
        np.testing.assert_array_equal(X_train, self.X[:-4])
        np.testing.assert_array_equal(X_test, self.X[-4:])
        np.testing.assert_array_equal(y_train, self.y[:-4])
        np.testing.assert_array_equal(y_test, self.y[-4:])

    def test_stratification_preserves_class_counts_and_exact_size(self):
        _, X_test, _, y_test = train_test_split(
            self.X, self.y, test_size=5, random_state=3, stratify=self.y
        )
        self.assertEqual(X_test.shape[0], 5)
        self.assertEqual(np.count_nonzero(y_test == "a"), 3)
        self.assertEqual(np.count_nonzero(y_test == "b"), 2)

    def test_stratification_rejects_classes_missing_from_either_subset(self):
        with self.assertRaisesRegex(ValueError, "every class"):
            train_test_split(
                self.X[:4], ["a", "a", "b", "b"],
                test_size=1, random_state=1, stratify=["a", "a", "b", "b"]
            )
        with self.assertRaisesRegex(ValueError, "at least two"):
            train_test_split(
                self.X[:6], ["a", "a", "a", "a", "b", "c"],
                test_size=3, random_state=1,
                stratify=["a", "a", "a", "a", "b", "c"]
            )

    def test_invalid_test_sizes_and_options_raise(self):
        for value in (0, -1, 20, 1.0, 0.0, -0.2, 1.2, True, "0.2"):
            with self.subTest(test_size=value):
                with self.assertRaises(ValueError):
                    train_test_split(self.X, self.y, test_size=value)
        for kwargs in (
            {"shuffle": 1},
            {"shuffle": False, "random_state": 1},
            {"stratify": self.y, "shuffle": False},
            {"random_state": -1},
            {"random_state": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    train_test_split(self.X, self.y, **kwargs)

    def test_invalid_data_and_stratification_raise(self):
        invalid_cases = (
            ([], []),
            ([[1.0], [2.0]], [0]),
            ([[1.0, np.nan], [2.0, 3.0]], [0, 1]),
            ([[1.0 + 1.0j], [2.0 + 2.0j]], [0, 1]),
            ([[1.0], [2.0]], [[0], [1]]),
        )
        for X, y in invalid_cases:
            with self.subTest(X=X, y=y):
                with self.assertRaises(ValueError):
                    train_test_split(X, y)
        with self.assertRaises(ValueError):
            train_test_split(self.X, self.y, stratify=["a"])
        with self.assertRaises(ValueError):
            train_test_split(self.X, self.y, stratify=["a"] * 10 + [None] * 10)


class TestKFold(unittest.TestCase):
    def test_folds_cover_every_sample_once_and_are_balanced(self):
        X = np.arange(11).reshape(-1, 1)
        splits = list(KFold(n_splits=4).split(X))
        test_indices = np.concatenate([test for _, test in splits])
        np.testing.assert_array_equal(np.sort(test_indices), np.arange(11))
        self.assertEqual([len(test) for _, test in splits], [3, 3, 3, 2])
        for train, test in splits:
            self.assertEqual(np.intersect1d(train, test).size, 0)
            self.assertEqual(train.size + test.size, X.shape[0])

    def test_shuffled_folds_are_reproducible(self):
        X = np.arange(20).reshape(-1, 1)
        first = list(KFold(5, shuffle=True, random_state=9).split(X))
        second = list(KFold(5, shuffle=True, random_state=9).split(X))
        for (train_a, test_a), (train_b, test_b) in zip(first, second):
            np.testing.assert_array_equal(train_a, train_b)
            np.testing.assert_array_equal(test_a, test_b)

    def test_get_n_splits_and_invalid_configuration(self):
        self.assertEqual(KFold(3).get_n_splits(), 3)
        for value in (0, 1, 2.5, True):
            with self.subTest(n_splits=value):
                with self.assertRaises(ValueError):
                    KFold(value)
        with self.assertRaises(ValueError):
            KFold(3, shuffle=False, random_state=1)
        with self.assertRaises(ValueError):
            list(KFold(4).split([[1], [2], [3]]))


class TestStratifiedKFold(unittest.TestCase):
    def setUp(self):
        self.X = np.arange(24).reshape(12, 2)
        self.y = np.array(["cat"] * 6 + ["dog"] * 4 + ["bird"] * 2, dtype=object)

    def test_every_fold_contains_each_class_and_all_samples_are_tested_once(self):
        splits = list(StratifiedKFold(2).split(self.X, self.y))
        all_test = np.concatenate([test for _, test in splits])
        np.testing.assert_array_equal(np.sort(all_test), np.arange(12))
        for train, test in splits:
            self.assertEqual(np.intersect1d(train, test).size, 0)
            self.assertEqual(set(self.y[test]), {"cat", "dog", "bird"})
            self.assertEqual(len(train) + len(test), 12)

    def test_shuffled_stratified_folds_are_reproducible(self):
        first = list(
            StratifiedKFold(2, shuffle=True, random_state=11).split(self.X, self.y)
        )
        second = list(
            StratifiedKFold(2, shuffle=True, random_state=11).split(self.X, self.y)
        )
        for (train_a, test_a), (train_b, test_b) in zip(first, second):
            np.testing.assert_array_equal(train_a, train_b)
            np.testing.assert_array_equal(test_a, test_b)

    def test_uneven_class_sizes_are_distributed_as_evenly_as_possible(self):
        y = np.array(["a"] * 7 + ["b"] * 5, dtype=object)
        folds = list(StratifiedKFold(3).split(np.arange(12).reshape(-1, 1), y))
        counts = [
            (np.count_nonzero(y[test] == "a"), np.count_nonzero(y[test] == "b"))
            for _, test in folds
        ]
        self.assertEqual(sorted(a for a, _ in counts), [2, 2, 3])
        self.assertEqual(sorted(b for _, b in counts), [1, 2, 2])

    def test_rejects_rare_classes_mismatched_labels_and_missing_labels(self):
        with self.assertRaisesRegex(ValueError, "at least n_splits"):
            list(StratifiedKFold(3).split(self.X, ["a"] * 10 + ["b"] * 2))
        with self.assertRaises(ValueError):
            list(StratifiedKFold(2).split(self.X, self.y[:-1]))
        with self.assertRaises(ValueError):
            list(StratifiedKFold(2).split(self.X, ["a"] * 11 + [None]))

    def test_invalid_configuration_raises(self):
        with self.assertRaises(ValueError):
            StratifiedKFold(1)
        with self.assertRaises(ValueError):
            StratifiedKFold(2, shuffle=False, random_state=3)


class TestCrossValScore(unittest.TestCase):
    def test_accuracy_uses_stratified_folds_and_returns_one_score_per_fold(self):
        X = np.arange(40, dtype=float).reshape(20, 2)
        y = np.array(["a"] * 10 + ["b"] * 10, dtype=object)
        scores = cross_val_score(MajorityClassifier(), X, y, cv=5)
        self.assertEqual(scores.shape, (5,))
        np.testing.assert_allclose(scores, 0.5)

    def test_regression_scoring_supports_r2_and_negative_errors(self):
        X = np.arange(20, dtype=float).reshape(-1, 1)
        y = 2.0 * X[:, 0] + 1.0
        model = MeanRegressor()
        r2 = cross_val_score(model, X, y, cv=4, scoring="r2")
        mse = cross_val_score(
            model, X, y, cv=4, scoring="neg_mean_squared_error"
        )
        self.assertEqual(r2.shape, (4,))
        self.assertTrue(np.all(np.isfinite(r2)))
        self.assertTrue(np.all(mse <= 0.0))

    def test_custom_splitter_and_callable_scorer_are_supported(self):
        X = np.arange(12, dtype=float).reshape(-1, 1)
        y = X[:, 0] * 3.0
        scores = cross_val_score(
            MeanRegressor(),
            X,
            y,
            cv=KFold(3, shuffle=True, random_state=5),
            scoring=lambda actual, predicted: -np.mean(np.abs(actual - predicted)),
        )
        self.assertEqual(scores.shape, (3,))
        self.assertTrue(np.all(scores <= 0.0))

    def test_original_estimator_is_not_fitted_or_mutated(self):
        X = np.arange(12, dtype=float).reshape(-1, 1)
        y = 2.0 * X[:, 0]
        model = MeanRegressor()
        model.mean_ = 123.0
        cross_val_score(model, X, y, cv=3, scoring="r2")
        self.assertEqual(model.mean_, 123.0)

    def test_invalid_estimators_cv_scoring_and_split_indices_raise(self):
        X = np.arange(12, dtype=float).reshape(-1, 1)
        y = X[:, 0]
        for estimator in (None, object()):
            with self.subTest(estimator=estimator):
                with self.assertRaises(ValueError):
                    cross_val_score(estimator, X, y, cv=3, scoring="r2")
        for cv in (1, True, 2.5, None):
            with self.subTest(cv=cv):
                with self.assertRaises(ValueError):
                    cross_val_score(MeanRegressor(), X, y, cv=cv, scoring="r2")
        with self.assertRaises(ValueError):
            cross_val_score(MeanRegressor(), X, y, cv=3, scoring="unknown")

        class OverlappingSplitter:
            def split(self, X, y=None):
                yield np.array([0, 1, 2]), np.array([2, 3])

        class NonIntegerSplitter:
            def split(self, X, y=None):
                yield np.array([0.0, 1.0]), np.array([2.0, 3.0])

        with self.assertRaisesRegex(ValueError, "overlap"):
            cross_val_score(
                MeanRegressor(), X, y, cv=OverlappingSplitter(), scoring="r2"
            )
        with self.assertRaisesRegex(ValueError, "must be integers"):
            cross_val_score(
                MeanRegressor(), X, y, cv=NonIntegerSplitter(), scoring="r2"
            )

    def test_non_finite_scorer_output_raises(self):
        X = np.arange(12, dtype=float).reshape(-1, 1)
        y = X[:, 0]
        with self.assertRaises(FloatingPointError):
            cross_val_score(
                MeanRegressor(),
                X,
                y,
                cv=3,
                scoring=lambda actual, predicted: np.nan,
            )


if __name__ == "__main__":
    unittest.main()
