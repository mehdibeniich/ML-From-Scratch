
"""Demonstrate leakage-safe preprocessing with Pipeline and cross-validation."""

import numpy as np

from ml_from_scratch import (
    KNeighborsClassifier,
    Pipeline,
    StandardScaler,
    accuracy_score,
    cross_val_score,
    train_test_split,
)

rng = np.random.default_rng(42)
X = rng.normal(size=(160, 2))
X[:, 1] *= 250.0
boundary = 0.7 * X[:, 0] + 0.002 * X[:, 1]
y = np.where(boundary > 0.0, "positive", "negative")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = Pipeline([
    ("scale", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5)),
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("Holdout accuracy:", round(accuracy_score(y_test, predictions), 3))
print("Fitted training means:", model.named_steps["scale"].mean_)
print("Fitted training scales:", model.named_steps["scale"].scale_)

# Each cross-validation fold fits its own scaler on training rows only.
scores = cross_val_score(
    Pipeline([
        ("scale", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
    ]),
    X,
    y,
    cv=5,
    scoring="accuracy",
)
print("Cross-validation scores:", np.round(scores, 3))
print("Mean cross-validation accuracy:", round(scores.mean(), 3))
