"""Runnable train/test split and cross-validation example."""

import numpy as np

from ml_from_scratch import (
    GaussianNB,
    KFold,
    LinearRegression,
    accuracy_score,
    cross_val_score,
    r2_score,
    train_test_split,
)

rng = np.random.default_rng(42)

# A two-class dataset for stratified holdout and classification CV.
X_class = np.vstack(
    (
        rng.normal(loc=(-2.0, -1.0), scale=0.7, size=(40, 2)),
        rng.normal(loc=(2.0, 1.0), scale=0.7, size=(40, 2)),
    )
)
y_class = np.array(["west"] * 40 + ["east"] * 40, dtype=object)

X_train, X_test, y_train, y_test = train_test_split(
    X_class,
    y_class,
    test_size=0.25,
    random_state=42,
    stratify=y_class,
)
classifier = GaussianNB().fit(X_train, y_train)
print("Holdout accuracy:", round(accuracy_score(y_test, classifier.predict(X_test)), 3))

classification_scores = cross_val_score(
    GaussianNB(),
    X_class,
    y_class,
    cv=5,
    scoring="accuracy",
)
print("Classification fold scores:", np.round(classification_scores, 3))
print("Mean classification accuracy:", round(classification_scores.mean(), 3))

# A regression dataset evaluated with shuffled K-fold splits.
X_regression = np.linspace(-3.0, 3.0, 80).reshape(-1, 1)
y_regression = 4.0 * X_regression[:, 0] - 1.5
y_regression += rng.normal(scale=0.15, size=X_regression.shape[0])

X_train, X_test, y_train, y_test = train_test_split(
    X_regression,
    y_regression,
    test_size=0.2,
    random_state=42,
)
regressor = LinearRegression(learning_rate=0.05, n_iterations=2000).fit(
    X_train, y_train
)
print("Holdout R2:", round(r2_score(y_test, regressor.predict(X_test)), 3))

regression_scores = cross_val_score(
    LinearRegression(learning_rate=0.05, n_iterations=2000),
    X_regression,
    y_regression,
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
    scoring="r2",
)
print("Regression fold scores:", np.round(regression_scores, 3))
print("Mean regression R2:", round(regression_scores.mean(), 3))
