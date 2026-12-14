# Classification metrics: precision, recall, and F1

The `ml_from_scratch` package exposes `precision_score`, `recall_score`,
and `f1_score`. Each accepts the same arguments:

```python
score(y_true, y_pred, average="binary", pos_label=1, labels=None, zero_division=0)
```

- `average="binary"`: score the `pos_label` class. Exactly two classes must
  occur in the input. The default positive label is `1`.
- `average="micro"`: aggregate true positives, false positives, and false
  negatives across classes before calculating the score.
- `average="macro"`: calculate each class score and take the unweighted mean.
- `average="weighted"`: average per-class scores weighted by true class support.
- `average=None`: return a NumPy array of per-class scores.
- `labels`: optionally fixes class order and can include classes not observed
  in the input. Every observed true or predicted class must be included.
- `zero_division`: choose `0` or `1` for a score whose denominator is zero.

For single-label multiclass problems, micro precision, micro recall, and micro
F1 all equal accuracy. Macro averaging treats classes equally; weighted
averaging accounts for class frequency.

Run the complete example from the repository root after installing
`requirements.txt`:

```bash
PYTHONPATH=src python examples/classification_metrics_demo.py
```

Focused tests cover binary and string labels, multiclass averaging, custom
positive labels, class-order control, zero-denominator behavior, and invalid
inputs.


## Balanced accuracy

`balanced_accuracy_score(y_true, y_pred, labels=None, zero_division=0)`
returns the arithmetic mean of per-class recall. Unlike ordinary accuracy,
it gives every class equal weight, making it useful when class frequencies
are imbalanced.

```python
from ml_from_scratch import balanced_accuracy_score

y_true = [0, 0, 0, 1]
y_pred = [0, 0, 0, 0]

print(balanced_accuracy_score(y_true, y_pred))  # 0.5
```

An optional `labels` sequence controls class inclusion and order; it may
include classes absent from the observations. Their recall uses
`zero_division`, which must be 0 or 1. All classes observed in either
input must be included when `labels` is supplied.
