
# Data Splitting, Cross-Validation, and Pipelines

The model-selection module provides reusable data partitioning, fold-based
evaluation, and preprocessing-safe estimator composition. It uses NumPy only.

## Train/test splitting

Use train_test_split to create one holdout set:

~~~python
from ml_from_scratch import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
~~~

The function returns NumPy arrays in the order
X_train, X_test, y_train, y_test. A fractional test_size is rounded up to a
whole sample; an integer is interpreted as an exact test count. With
shuffle=False, the first samples form the training set and the final samples
form the test set. Stratification requires shuffling and keeps every class in
both subsets.

## K-fold cross-validation

KFold partitions the sample indices into folds whose sizes differ by at most
one. Each fold is used once for testing while all remaining folds are used for
training.

~~~python
from ml_from_scratch import KFold

splitter = KFold(n_splits=5, shuffle=True, random_state=42)
for train_indices, test_indices in splitter.split(X):
    print(train_indices, test_indices)
~~~

Set shuffle=True to randomize fold membership. A fixed random_state makes the
split reproducible. When shuffle=False, random_state must be None.

## Stratified K-fold cross-validation

StratifiedKFold preserves class proportions as closely as possible and places
at least one sample from every class in every test fold.

~~~python
from ml_from_scratch import StratifiedKFold

splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for train_indices, test_indices in splitter.split(X, y):
    print(train_indices, test_indices)
~~~

Every class must contain at least n_splits samples. For small or highly
imbalanced datasets, choose fewer folds or collect more examples when a rare
class cannot appear in every test fold.

## Evaluating estimators

cross_val_score fits a fresh deep copy of an estimator on each training fold
and returns one score per test fold. The original estimator is not fitted or
modified.

~~~python
from ml_from_scratch import GaussianNB, cross_val_score

scores = cross_val_score(
    GaussianNB(), X, y, cv=5, scoring="accuracy"
)
print("Fold scores:", scores)
print("Mean accuracy:", scores.mean())
print("Score standard deviation:", scores.std())
~~~

An integer cv uses StratifiedKFold for accuracy scoring and KFold for other
scoring choices. Pass an explicit splitter when you need a different policy.

Supported scoring names:

| Scoring | Meaning |
|---|---|
| accuracy | Fraction of correct class predictions |
| r2 | Coefficient of determination |
| neg_mean_squared_error | Negative mean squared error |
| neg_mean_absolute_error | Negative mean absolute error |
| mean_squared_error | Positive mean squared error |
| mean_absolute_error | Positive mean absolute error |

A custom scorer can be supplied as a callable with the signature
scoring(y_true, y_pred) and must return one finite numeric value. Negative
error scores follow the convention that larger scores are better.

For regression, select a regression metric explicitly:

~~~python
from ml_from_scratch import KFold, LinearRegression, cross_val_score

scores = cross_val_score(
    LinearRegression(learning_rate=0.01, n_iterations=2000),
    X_regression,
    y_regression,
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
    scoring="r2",
)
~~~

R² requires at least two observations in every test fold. Choose a fold count
that leaves enough test samples.

## Leakage-safe preprocessing with Pipeline

Fitting a scaler or dimensionality-reduction model once on the full dataset
before cross-validation leaks information from validation folds into training.
Pipeline prevents this by fitting each intermediate transformer only on the
current training partition.

Each intermediate step must provide fit(X) and transform(X). The final step
must provide fit(X, y) and predict(X). Step names must be unique public
Python identifiers. Transformers must preserve the number of samples and
return finite, real-valued two-dimensional feature arrays.

~~~python
from ml_from_scratch import (
    KNeighborsClassifier,
    Pipeline,
    StandardScaler,
    cross_val_score,
)

model = Pipeline([
    ("scale", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5)),
])
scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
print("Fold scores:", scores)
print("Mean accuracy:", scores.mean())
~~~

cross_val_score deep-copies the complete pipeline for each fold. Pipeline.fit
then fits that fold's scaler on its training rows and applies the learned
statistics to its validation rows only. Do not scale the full dataset before
calling cross_val_score.

Pipeline deep-copies its configured steps before fitting and commits the new
fitted steps only when every step succeeds. A failed refit therefore leaves a
previously fitted pipeline unchanged. Inspect fitted components through
pipeline.named_steps["scale"] or pipeline.named_steps["knn"]; the original
objects passed to the constructor are not mutated. predict_proba is available
when the final estimator implements it, and classes_ is exposed when the
final estimator provides it.

## Runnable examples

From the repository root:

    PYTHONPATH=src python examples/model_selection_demo.py
    PYTHONPATH=src python examples/pipeline_demo.py

The implementation focuses on ordinary independent and identically
distributed samples. Group-aware splitting, time-series splitting, nested
cross-validation, sample weights, and parallel evaluation are not included.
