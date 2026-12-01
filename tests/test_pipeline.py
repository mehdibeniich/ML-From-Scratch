
import unittest

import numpy as np

from ml_from_scratch import (
    KFold,
    KNeighborsClassifier,
    Pipeline,
    StandardScaler,
    cross_val_score,
)


class MeanRegressor:
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_, dtype=float)


class RejectNegativeTransformer:
    def fit(self, X):
        if np.any(X < 0):
            raise ValueError("negative values are not supported")
        self.mean_ = np.mean(X, axis=0)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) - self.mean_


class RowDroppingTransformer:
    def fit(self, X):
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:-1]


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.X = np.array([
            [0.0, 0.0], [0.2, 0.1], [0.8, 0.9], [1.0, 1.0],
            [1.2, 1.1], [2.0, 2.0], [2.2, 2.1], [3.0, 3.0],
        ])
        self.y = np.array(
            ["low", "low", "low", "low", "high", "high", "high", "high"]
        )

    def classifier_pipeline(self):
        return Pipeline([
            ("scale", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=1)),
        ])

    def test_fit_predict_probability_and_named_steps(self):
        pipeline = self.classifier_pipeline()
        self.assertIs(pipeline.fit(self.X, self.y), pipeline)
        np.testing.assert_array_equal(
            pipeline.predict([[0.1, 0.1], [2.5, 2.5]]), ["low", "high"]
        )
        probabilities = pipeline.predict_proba([[0.1, 0.1], [2.5, 2.5]])
        self.assertEqual(probabilities.shape, (2, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        np.testing.assert_array_equal(pipeline.classes_, ["high", "low"])
        self.assertEqual(set(pipeline.named_steps), {"scale", "knn"})
        self.assertEqual(pipeline.n_features_in_, 2)

    def test_scaler_learns_only_from_training_partition(self):
        pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=1)),
        ]).fit([[0.0], [2.0]], [0, 1])
        np.testing.assert_allclose(pipeline.named_steps["scale"].mean_, [1.0])
        np.testing.assert_allclose(
            pipeline.named_steps["scale"].transform([[100.0]]), [[99.0]]
        )

    def test_cross_validation_fits_a_fresh_pipeline_for_each_fold(self):
        pipeline = self.classifier_pipeline()
        scores = cross_val_score(
            pipeline, self.X, self.y,
            cv=KFold(n_splits=4, shuffle=True, random_state=12),
            scoring="accuracy",
        )
        self.assertEqual(scores.shape, (4,))
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertFalse(pipeline._is_fitted)
        self.assertIsNone(pipeline.n_features_in_)

    def test_prediction_requires_fit(self):
        pipeline = self.classifier_pipeline()
        with self.assertRaisesRegex(RuntimeError, "Call fit"):
            pipeline.predict([[0.0, 0.0]])
        with self.assertRaisesRegex(RuntimeError, "Call fit"):
            pipeline.predict_proba([[0.0, 0.0]])

    def test_predict_proba_requires_final_estimator_support(self):
        pipeline = Pipeline([("regressor", MeanRegressor())]).fit(
            self.X, np.arange(self.X.shape[0], dtype=float)
        )
        with self.assertRaisesRegex(AttributeError, "predict_proba"):
            pipeline.predict_proba([[0.5, 0.5]])

    def test_invalid_feature_arrays_are_rejected(self):
        pipeline = self.classifier_pipeline().fit(self.X, self.y)
        invalid = (
            [1.0, 2.0],
            np.empty((0, 2)),
            np.array([[np.nan, 1.0]]),
            np.array([[np.inf, 1.0]]),
            np.array([[1.0 + 2.0j, 1.0]]),
        )
        for X in invalid:
            with self.subTest(X=X):
                with self.assertRaises(ValueError):
                    pipeline.predict(X)

    def test_feature_count_must_match_fit(self):
        pipeline = self.classifier_pipeline().fit(self.X, self.y)
        with self.assertRaisesRegex(ValueError, "same number of features"):
            pipeline.predict([[1.0]])

    def test_target_length_must_match_training_rows(self):
        with self.assertRaisesRegex(ValueError, "same number of samples"):
            self.classifier_pipeline().fit(self.X, self.y[:-1])

    def test_transformers_must_preserve_sample_count(self):
        pipeline = Pipeline([
            ("drop_rows", RowDroppingTransformer()),
            ("regressor", MeanRegressor()),
        ])
        with self.assertRaisesRegex(ValueError, "preserve the number of samples"):
            pipeline.fit(self.X, np.arange(self.X.shape[0], dtype=float))

    def test_failed_refit_preserves_previous_fitted_pipeline(self):
        pipeline = Pipeline([
            ("center", RejectNegativeTransformer()),
            ("knn", KNeighborsClassifier(n_neighbors=1)),
        ]).fit(self.X, self.y)
        predictions = pipeline.predict(self.X[:2])
        previous_mean = pipeline.named_steps["center"].mean_.copy()

        with self.assertRaisesRegex(ValueError, "negative values"):
            pipeline.fit([[-1.0, 0.0], [1.0, 1.0]], ["low", "high"])

        np.testing.assert_array_equal(pipeline.predict(self.X[:2]), predictions)
        np.testing.assert_array_equal(
            pipeline.named_steps["center"].mean_, previous_mean
        )

    def test_fit_transform_and_fit_then_transform_paths(self):
        pipeline = self.classifier_pipeline().fit(self.X, self.y)
        self.assertEqual(pipeline.predict(self.X).shape, (self.X.shape[0],))
        fallback = Pipeline([
            ("center", RejectNegativeTransformer()),
            ("regressor", MeanRegressor()),
        ]).fit(self.X + 1.0, np.arange(self.X.shape[0], dtype=float))
        self.assertTrue(np.all(np.isfinite(fallback.predict(self.X + 1.0))))

    def test_constructor_rejects_invalid_steps(self):
        scaler = StandardScaler()
        estimator = KNeighborsClassifier(n_neighbors=1)
        invalid_steps = (
            [],
            "not a sequence",
            [("bad-name", estimator)],
            [("scale", scaler), ("scale", estimator)],
            [("scale", scaler), ("named_steps", estimator)],
            [("missing", None)],
            [(("not", "a name"), estimator)],
            [("not_a_transformer", object()), ("model", estimator)],
            [("not_an_estimator", scaler)],
            [("model", object())],
        )
        for steps in invalid_steps:
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    Pipeline(steps)


if __name__ == "__main__":
    unittest.main()
