import unittest

import numpy as np

from ml_from_scratch import RandomForestRegressor


class TestRandomForestRegressor(unittest.TestCase):
    def setUp(self):
        self.X = np.arange(10, dtype=float).reshape(-1, 1)
        self.y = 1.75 * self.X[:, 0] + 2.0

    def test_fit_returns_self_and_predicts_training_targets_without_bootstrap(self):
        model = RandomForestRegressor(
            n_estimators=7, bootstrap=False, random_state=4
        ).fit(self.X, self.y)
        self.assertIs(model.fit(self.X, self.y), model)
        np.testing.assert_allclose(model.predict(self.X), self.y)
        self.assertEqual(len(model.estimators_), 7)
        self.assertEqual(model.n_features_in_, 1)

    def test_bootstrap_samples_have_original_size_and_are_reproducible(self):
        first = RandomForestRegressor(
            n_estimators=8, random_state=12
        ).fit(self.X, self.y)
        second = RandomForestRegressor(
            n_estimators=8, random_state=12
        ).fit(self.X, self.y)

        for left, right in zip(
            first.estimators_samples_, second.estimators_samples_
        ):
            np.testing.assert_array_equal(left, right)
            self.assertEqual(left.shape, (self.X.shape[0],))
        np.testing.assert_allclose(first.predict(self.X), second.predict(self.X))

    def test_disabling_bootstrap_uses_every_training_row(self):
        model = RandomForestRegressor(
            n_estimators=3, bootstrap=False, random_state=2
        ).fit(self.X, self.y)
        expected = np.arange(self.X.shape[0])
        for indices in model.estimators_samples_:
            np.testing.assert_array_equal(indices, expected)

    def test_prediction_is_the_mean_of_tree_predictions(self):
        model = RandomForestRegressor(
            n_estimators=5, max_depth=2, random_state=7
        ).fit(self.X, self.y)
        X_test = [[1.5], [4.5], [8.5]]
        expected = np.mean(
            np.vstack([tree.predict(X_test) for tree in model.estimators_]),
            axis=0,
        )
        np.testing.assert_allclose(model.predict(X_test), expected)

    def test_single_sample_prediction_is_supported(self):
        model = RandomForestRegressor(
            n_estimators=5, bootstrap=False, random_state=1
        ).fit(self.X, self.y)
        self.assertEqual(model.predict([2.0]).shape, (1,))

    def test_feature_importance_and_constant_targets(self):
        X = np.column_stack((np.arange(8, dtype=float), np.ones(8)))
        y = np.array([0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 5.0])
        model = RandomForestRegressor(
            n_estimators=10, bootstrap=False, random_state=3
        ).fit(X, y)
        np.testing.assert_allclose(model.feature_importances_, [1.0, 0.0])

        constant = RandomForestRegressor(
            n_estimators=4, random_state=3
        ).fit(self.X, np.full(self.X.shape[0], 6.0))
        np.testing.assert_allclose(constant.predict(self.X), 6.0)
        np.testing.assert_array_equal(constant.feature_importances_, [0.0])

    def test_prediction_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            RandomForestRegressor(n_estimators=2).predict([[0.0]])

    def test_rejects_invalid_hyperparameters(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(n_estimators=value):
                with self.assertRaises(ValueError):
                    RandomForestRegressor(n_estimators=value)

        for kwargs in (
            {"bootstrap": 1},
            {"max_depth": -1},
            {"min_samples_split": 1},
            {"max_features": "invalid"},
            {"random_state": -1},
            {"random_state": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RandomForestRegressor(**kwargs)

        with self.assertRaises(ValueError):
            RandomForestRegressor(max_features=3).fit(
                [[0.0, 1.0], [1.0, 2.0]], [0.0, 1.0]
            )

    def test_rejects_invalid_training_and_prediction_data(self):
        invalid_training = (
            ([], []),
            ([[]], [0.0]),
            ([[0.0], [np.nan]], [0.0, 1.0]),
            ([[0.0], [1.0]], [0.0]),
            ([[0.0], [1.0]], [[0.0], [1.0]]),
            ([[0.0], [1.0]], [0.0, np.inf]),
        )
        for X, y in invalid_training:
            with self.subTest(X=X, y=y):
                with self.assertRaises(ValueError):
                    RandomForestRegressor(n_estimators=2).fit(X, y)

        with self.assertRaises(ValueError):
            RandomForestRegressor(n_estimators=2).fit(
                np.array([[1.0 + 1.0j], [2.0 + 2.0j]]), [0.0, 1.0]
            )

        model = RandomForestRegressor(n_estimators=3).fit(self.X, self.y)
        for invalid_X in ([[0.0, 1.0]], [[np.inf]], np.empty((0, 1))):
            with self.subTest(X=invalid_X):
                with self.assertRaises(ValueError):
                    model.predict(invalid_X)

    def test_failed_refit_preserves_previous_forest(self):
        model = RandomForestRegressor(
            n_estimators=5, random_state=8
        ).fit(self.X, self.y)
        old_estimators = model.estimators_
        old_predictions = model.predict(self.X)
        old_importances = model.feature_importances_.copy()

        with self.assertRaises(ValueError):
            model.fit([[0.0], [1.0]], [0.0])

        self.assertIs(model.estimators_, old_estimators)
        np.testing.assert_array_equal(model.predict(self.X), old_predictions)
        np.testing.assert_array_equal(
            model.feature_importances_, old_importances
        )


if __name__ == "__main__":
    unittest.main()
