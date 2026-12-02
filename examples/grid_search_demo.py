"""Tune a leakage-safe KNN pipeline with exhaustive cross-validation."""

import numpy as np

from ml_from_scratch import (
    GridSearchCV,
    KNeighborsClassifier,
    Pipeline,
    StandardScaler,
    StratifiedKFold,
)


low = np.column_stack((
    np.linspace(-2.0, -0.6, 10),
    np.linspace(-1.0, -0.3, 10),
))
high = np.column_stack((
    np.linspace(0.6, 2.0, 10),
    np.linspace(0.3, 1.0, 10),
))
X = np.vstack((low, high))
y = np.array(["low"] * len(low) + ["high"] * len(high))

pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("knn", KNeighborsClassifier()),
])
search = GridSearchCV(
    pipeline,
    {"knn__n_neighbors": [1, 3, 5]},
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring="accuracy",
)
search.fit(X, y)

print("Best parameters:", search.best_params_)
print("Mean cross-validation accuracy:", round(search.best_score_, 3))
print("Predictions:", search.predict([[-1.5, -0.7], [1.5, 0.7]]))
