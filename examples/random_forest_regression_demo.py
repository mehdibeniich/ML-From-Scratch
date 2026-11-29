"""Demonstrate Random Forest regression on a noisy nonlinear dataset."""

import numpy as np

from ml_from_scratch import (
    RandomForestRegressor,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

rng = np.random.default_rng(42)
X = np.linspace(-3.0, 3.0, 90).reshape(-1, 1)
y = np.sin(X[:, 0]) + 0.12 * rng.normal(size=X.shape[0])

indices = rng.permutation(X.shape[0])
train_indices, test_indices = indices[:70], indices[70:]
X_train, X_test = X[train_indices], X[test_indices]
y_train, y_test = y[train_indices], y[test_indices]

model = RandomForestRegressor(
    n_estimators=60,
    max_depth=8,
    max_features=1.0,
    bootstrap=True,
    random_state=42,
).fit(X_train, y_train)

predictions = model.predict(X_test)
print("Mean squared error:", round(mean_squared_error(y_test, predictions), 4))
print("Mean absolute error:", round(mean_absolute_error(y_test, predictions), 4))
print("R² score:", round(r2_score(y_test, predictions), 4))
print("Feature importances:", np.round(model.feature_importances_, 3))
