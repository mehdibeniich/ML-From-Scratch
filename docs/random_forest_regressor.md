# Decision Tree and Random Forest Regression

This module adds regression counterparts to the project's classification
trees and forests. It uses NumPy only and keeps the same estimator workflow:
construct, call fit(X, y), then call predict(X).

## DecisionTreeRegressor

A regression tree predicts the mean target value of the leaf reached by a
sample. At each node, it considers candidate feature thresholds and selects
the split with the smallest weighted child mean-squared error:

\[
\operatorname{MSE}_{children}
=\frac{n_L}{n}\operatorname{MSE}(y_L)
+\frac{n_R}{n}\operatorname{MSE}(y_R)
\]

Candidate thresholds are considered only between distinct adjacent feature
values. Prefix sums and squared prefix sums evaluate candidate split errors
without repeatedly slicing and recomputing every child variance. Targets are
centered before these calculations to reduce cancellation for data with a
large offset.

## API

from ml_from_scratch import DecisionTreeRegressor

tree = DecisionTreeRegressor(
    max_depth=None,
    min_samples_split=2,
    max_features=None,
    random_state=42,
)
tree.fit(X_train, y_train)
predictions = tree.predict(X_test)

- max_depth=0 creates a single leaf predicting the training-target mean.
- min_samples_split prevents small nodes from being split.
- max_features accepts None, "sqrt", "log2", a positive integer, or a
  fraction in (0, 1].
- random_state makes feature-subset selection reproducible.
- feature_importances_ contains normalized, sample-weighted reductions in
  node MSE; it is all zeros when no useful split is made.
- best_regression_split(X, y, feature_indices=None) exposes the split-search
  primitive and returns None when no threshold improves the parent MSE.

## RandomForestRegressor

A random forest trains multiple regression trees on bootstrap samples and
averages their predictions:

\[
\hat{y}(x)=\frac{1}{T}\sum_{t=1}^{T} f_t(x)
\]

from ml_from_scratch import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=None,
    min_samples_split=2,
    max_features=1.0,
    bootstrap=True,
    random_state=42,
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(model.feature_importances_)

- n_estimators must be a positive integer.
- bootstrap=True samples the original number of rows with replacement for
  each tree. Set it to False to train each tree on every row.
- max_features=1.0 considers all features at each split by default; "sqrt",
  "log2", integers, fractions, and None are also supported.
- estimators_ stores the fitted trees and estimators_samples_ stores each
  tree's row indices.
- feature_importances_ averages the trees' normalized MSE-reduction vectors.
- predict returns the arithmetic mean of the tree predictions.

Both estimators reject empty, non-finite, complex, or incorrectly shaped data.
They accept a single one-dimensional feature row during prediction and reject
prediction before fitting. A failed refit leaves the previously fitted model
intact.

## Runnable example

From the repository root:

    PYTHONPATH=src python examples/random_forest_regression_demo.py

The implementation is educational and single-process. It does not yet provide
parallel fitting, out-of-bag regression scores, sample weights, or missing-value
splits.
