import unittest

import numpy as np

from ml_from_scratch import DecisionTreeRegressor, best_regression_split


class TestDecisionTreeRegressor(unittest.TestCase):
    def setUp(self):
        self.X = np.arange(8, dtype=float).reshape(-1, 1)
        self.y = 2.5 * self.X[:, 0] - 3.0

    def test_fit_returns_self_and_predicts_training_targets(self):
        model = DecisionTreeRegressor().fit(self.X, self.y)
        self.assertIs(model.fit(self.X, self.y), model)
        np.testing.assert_allclose(model.predict(self.X), self.y)
        self.assertEqual(model.n_features_in_, 1)

    def test_single_sample_prediction_is_supported(self):
        model = DecisionTreeRegressor().fit(self.X, self.y)
        prediction = model.predict([2.5])
        self.assertEqual(prediction.shape, (1,))
        self.assertAlmostEqual(prediction[0], 3.25)

    def test_max_depth_zero_returns_the_target_mean(self):
        model = DecisionTreeRegressor(max_depth=0).fit(
            [[0.0], [1.0], [2.0], [3.0]], [1.0, 3.0, 5.0, 7.0]
        )
        np.testing.assert_allclose(model.predict([[0.0], [3.0]]), [4.0, 4.0])
        np.testing.assert_array_equal(model.feature_importances_, [0.0])

    def test_max_depth_and_min_samples_split_limit_growth(self):
        depth_limited = DecisionTreeRegressor(max_depth=1).fit(self.X, self.y)
        self.assertIn("feature_index", depth_limited.tree_)
        self.assertNotIn("feature_index", depth_limited.tree_["left"])
        self.assertNotIn("feature_index", depth_limited.tree_["right"])

        size_limited = DecisionTreeRegressor(min_samples_split=20).fit(
            self.X, self.y
        )
        self.assertNotIn("feature_index", size_limited.tree_)

    def test_constant_targets_and_unsplittable_features_make_leaf(self):
        constant = DecisionTreeRegressor().fit(self.X, np.full(8, 4.5))
        np.testing.assert_allclose(constant.predict(self.X), 4.5)
        np.testing.assert_array_equal(constant.feature_importances_, [0.0])

        unsplittable = DecisionTreeRegressor().fit(
            np.ones((4, 2)), [0.0, 1.0, 2.0, 3.0]
        )
        self.assertNotIn("feature_index", unsplittable.tree_)
        np.testing.assert_allclose(unsplittable.predict([[1.0, 1.0]]), [1.5])

    def test_feature_importance_identifies_informative_feature(self):
        X = np.column_stack((np.arange(8, dtype=float), np.ones(8)))
        y = np.array([0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 5.0])
        model = DecisionTreeRegressor().fit(X, y)
        np.testing.assert_allclose(model.feature_importances_, [1.0, 0.0])
        self.assertAlmostEqual(float(model.feature_importances_.sum()), 1.0)

    def test_best_regression_split_finds_minimum_error_boundary(self):
        X = [[0.0], [1.0], [2.0], [3.0]]
        y = [0.0, 0.0, 10.0, 10.0]
        split = best_regression_split(X, y)
        self.assertEqual(split[0], 0)
        self.assertAlmostEqual(split[1], 1.5)
        self.assertAlmostEqual(split[2], 0.0)

    def test_best_regression_split_restricts_and_orders_features(self):
        X = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
        y = [0.0, 0.0, 1.0, 1.0]
        split = best_regression_split(X, y, feature_indices=[1, 0])
        self.assertEqual(split[0], 0)
        with self.assertRaises(ValueError):
            best_regression_split(X, y, feature_indices=[0, 0])

    def test_constant_feature_has_no_candidate_split(self):
        X = [[0.0, 2.0], [1.0, 2.0], [2.0, 2.0], [3.0, 2.0]]
        y = [0.0, 0.0, 1.0, 1.0]
        self.assertIsNone(best_regression_split(X, y, feature_indices=[1]))

    def test_large_target_offset_keeps_a_valid_split(self):
        X = [[0.0], [1.0], [2.0], [3.0]]
        y = [1e12, 1e12, 1e12 + 10.0, 1e12 + 10.0]
        split = best_regression_split(X, y)
        self.assertIsNotNone(split)
        self.assertEqual(split[0], 0)
        self.assertAlmostEqual(split[2], 0.0)

    def test_random_feature_selection_is_reproducible(self):
        X = np.column_stack((self.X[:, 0], self.X[:, 0] ** 2, -self.X[:, 0]))
        first = DecisionTreeRegressor(max_features=1, random_state=19).fit(X, self.y)
        second = DecisionTreeRegressor(max_features=1, random_state=19).fit(X, self.y)

        def flatten(node):
            if "prediction" in node:
                return ("leaf", node["prediction"])
            return (
                "split",
                node["feature_index"],
                node["threshold"],
                flatten(node["left"]),
                flatten(node["right"]),
            )

        self.assertEqual(flatten(first.tree_), flatten(second.tree_))

    def test_prediction_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            DecisionTreeRegressor().predict([[0.0]])

    def test_rejects_invalid_hyperparameters(self):
        for kwargs in (
            {"max_depth": -1},
            {"max_depth": 1.5},
            {"max_depth": True},
            {"min_samples_split": 1},
            {"min_samples_split": 2.5},
            {"min_samples_split": True},
            {"max_features": 0},
            {"max_features": 1.5},
            {"max_features": 1.1},
            {"max_features": True},
            {"max_features": "invalid"},
            {"random_state": -1},
            {"random_state": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    DecisionTreeRegressor(**kwargs)

        with self.assertRaises(ValueError):
            DecisionTreeRegressor(max_features=3).fit([[0.0, 1.0]], [0.0])

    def test_rejects_invalid_training_and_prediction_data(self):
        invalid_training = (
            ([], []),
            ([[]], [0.0]),
            ([[0.0], [np.nan]], [0.0, 1.0]),
            ([[0.0], [np.inf]], [0.0, 1.0]),
            ([[0.0], [1.0]], [0.0]),
            ([[0.0], [1.0]], [[0.0], [1.0]]),
            ([[0.0], [1.0]], [0.0, np.nan]),
            ([[0.0], [1.0]], [0.0, None]),
        )
        for X, y in invalid_training:
            with self.subTest(X=X, y=y):
                with self.assertRaises(ValueError):
                    DecisionTreeRegressor().fit(X, y)

        with self.assertRaises(ValueError):
            DecisionTreeRegressor().fit(
                np.array([[1.0 + 1.0j], [2.0 + 2.0j]]), [0.0, 1.0]
            )

        model = DecisionTreeRegressor().fit(self.X, self.y)
        for invalid_X in (
            [[1.0, 2.0]],
            np.empty((0, 1)),
            [[np.nan]],
            [[np.inf]],
        ):
            with self.subTest(X=invalid_X):
                with self.assertRaises(ValueError):
                    model.predict(invalid_X)

    def test_failed_refit_preserves_previous_tree(self):
        model = DecisionTreeRegressor().fit(self.X, self.y)
        tree_before = model.tree_
        predictions_before = model.predict(self.X)
        importances_before = model.feature_importances_.copy()

        with self.assertRaises(ValueError):
            model.fit([[0.0], [1.0]], [0.0, np.nan])

        self.assertIs(model.tree_, tree_before)
        np.testing.assert_array_equal(model.predict(self.X), predictions_before)
        np.testing.assert_array_equal(
            model.feature_importances_, importances_before
        )


if __name__ == "__main__":
    unittest.main()
