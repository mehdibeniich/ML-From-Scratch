import unittest

import numpy as np

from ml_from_scratch import (
    GridSearchCV,
    KFold,
    KNeighborsClassifier,
    Pipeline,
    StandardScaler,
    StratifiedKFold,
)


class MeanRegressor:
    def __init__(self, offset=0.0):
        self.offset = float(offset)
        self.mean_ = None

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        if self.mean_ is None:
            raise RuntimeError("Call fit before predict")
        return np.full(len(X), self.mean_ + self.offset, dtype=float)


class CountingSplitter:
    def __init__(self):
        self.calls = 0

    def split(self, X, y=None):
        self.calls += 1
        indices = np.arange(len(X))
        yield indices[4:], indices[:4]
        yield indices[:4], indices[4:]


class TestGridSearchCV(unittest.TestCase):
    def setUp(self):
        self.X = np.array([
            [-2.0, -1.0], [-1.8, -0.9], [-1.5, -0.8],
            [-1.2, -0.6], [-0.9, -0.4], [-0.6, -0.3],
            [0.6, 0.3], [0.9, 0.4], [1.2, 0.6],
            [1.5, 0.8], [1.8, 0.9], [2.0, 1.0],
        ])
        self.y = np.array(["low"] * 6 + ["high"] * 6)

    def test_classifier_search_refits_best_estimator(self):
        estimator = KNeighborsClassifier(n_neighbors=1)
        search = GridSearchCV(
            estimator,
            {"n_neighbors": [1, 3, 5]},
            cv=StratifiedKFold(3, shuffle=True, random_state=12),
            scoring="accuracy",
        ).fit(self.X, self.y)

        self.assertIn(search.best_params_["n_neighbors"], [1, 3, 5])
        self.assertGreaterEqual(search.best_score_, 0.9)
        self.assertEqual(search.best_estimator_.n_neighbors, search.best_params_["n_neighbors"])
        np.testing.assert_array_equal(search.predict(self.X[:2]), ["low", "low"])
        self.assertEqual(search.cv_results_["mean_test_score"].shape, (3,))
        self.assertEqual(search.cv_results_["std_test_score"].shape, (3,))
        self.assertEqual(search.cv_results_["rank_test_score"].tolist(), [1, 2, 3])
        for fold_index in range(3):
            self.assertIn(f"split{fold_index}_test_score", search.cv_results_)

    def test_pipeline_nested_parameters_are_tuned_without_mutating_original(self):
        pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=1)),
        ])
        search = GridSearchCV(
            pipeline,
            {"knn__n_neighbors": [1, 3]},
            cv=StratifiedKFold(3, shuffle=True, random_state=7),
            scoring="accuracy",
        ).fit(self.X, self.y)

        self.assertIn(search.best_params_["knn__n_neighbors"], [1, 3])
        self.assertFalse(pipeline._is_fitted)
        self.assertEqual(pipeline.named_steps["knn"].n_neighbors, 1)
        self.assertTrue(search.best_estimator_._is_fitted)
        self.assertGreaterEqual(search.predict_proba(self.X[:2]).shape[1], 2)

    def test_regression_search_supports_negative_error_scoring(self):
        X = np.arange(18, dtype=float).reshape(-1, 1)
        y = 2.0 * X[:, 0] + 1.0
        search = GridSearchCV(
            MeanRegressor(),
            {"offset": [0.0, 100.0]},
            cv=KFold(3, shuffle=True, random_state=5),
            scoring="neg_mean_squared_error",
        ).fit(X, y)

        self.assertEqual(search.best_params_, {"offset": 0.0})
        self.assertGreater(
            search.best_score_,
            search.cv_results_["mean_test_score"][1],
        )
        np.testing.assert_allclose(search.predict([[0.0], [1.0]]), [18.0, 18.0])

    def test_positive_error_scoring_is_minimized(self):
        X = np.arange(18, dtype=float).reshape(-1, 1)
        y = 2.0 * X[:, 0] + 1.0
        search = GridSearchCV(
            MeanRegressor(),
            {"offset": [0.0, 100.0]},
            cv=KFold(3, shuffle=True, random_state=5),
            scoring="mean_squared_error",
        ).fit(X, y)
        self.assertEqual(search.best_params_, {"offset": 0.0})
        self.assertLess(
            search.best_score_,
            search.cv_results_["mean_test_score"][1],
        )

    def test_custom_splitter_is_materialized_only_once(self):
        splitter = CountingSplitter()
        X = np.arange(8, dtype=float).reshape(-1, 1)
        y = np.array([0, 0, 1, 1, 0, 0, 1, 1])
        GridSearchCV(
            KNeighborsClassifier(),
            {"n_neighbors": [1, 3]},
            cv=splitter,
            scoring="accuracy",
        ).fit(X, y)
        self.assertEqual(splitter.calls, 1)

    def test_refit_false_keeps_search_results_but_disables_prediction(self):
        X = np.arange(12, dtype=float).reshape(-1, 1)
        y = X[:, 0] * 2.0
        search = GridSearchCV(
            MeanRegressor(),
            {"offset": [0.0, 1.0]},
            cv=3,
            scoring="r2",
            refit=False,
        ).fit(X, y)

        self.assertIsNone(search.best_estimator_)
        self.assertIsNotNone(search.best_params_)
        with self.assertRaisesRegex(RuntimeError, "refit=True"):
            search.predict([[1.0]])

    def test_search_does_not_fit_or_mutate_original_estimator(self):
        estimator = KNeighborsClassifier(n_neighbors=1)
        GridSearchCV(
            estimator,
            {"n_neighbors": [1, 3]},
            cv=StratifiedKFold(3),
            scoring="accuracy",
        ).fit(self.X, self.y)
        self.assertIsNone(estimator._X_train)
        self.assertIsNone(estimator.classes_)

    def test_failed_refit_of_search_preserves_previous_results(self):
        search = GridSearchCV(
            KNeighborsClassifier(),
            {"n_neighbors": [1, 3]},
            cv=StratifiedKFold(3),
            scoring="accuracy",
        ).fit(self.X, self.y)
        previous_score = search.best_score_
        previous_params = dict(search.best_params_)

        with self.assertRaises(ValueError):
            search.fit([], [])

        self.assertEqual(search.best_score_, previous_score)
        self.assertEqual(search.best_params_, previous_params)
        self.assertTrue(search._is_fitted)

    def test_invalid_parameter_grids_and_refit_values_are_rejected(self):
        estimator = KNeighborsClassifier()
        invalid_grids = (
            {},
            [],
            {"unknown": [1]},
            {"n_neighbors": []},
            {"n_neighbors": 3},
            {"n_neighbors": "3"},
            {"n_neighbors": np.array(3)},
        )
        for grid in invalid_grids:
            with self.subTest(grid=grid):
                with self.assertRaises(ValueError):
                    GridSearchCV(estimator, grid)
        with self.assertRaises(ValueError):
            GridSearchCV(estimator, {"n_neighbors": [1]}, refit=1)

    def test_invalid_nested_pipeline_parameter_is_rejected(self):
        pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("knn", KNeighborsClassifier()),
        ])
        with self.assertRaisesRegex(ValueError, "unknown estimator parameter"):
            GridSearchCV(pipeline, {"knn__unknown": [1]})


if __name__ == "__main__":
    unittest.main()
