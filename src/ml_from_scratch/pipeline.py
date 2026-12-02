
"""Composable preprocessing and estimator pipelines implemented with NumPy."""

from copy import deepcopy
import inspect

import numpy as np


def _validate_feature_matrix(X, name="X"):
    """Return a finite, real-valued, non-empty two-dimensional array."""
    try:
        raw = np.asarray(X)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a rectangular numeric array") from exc
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real-valued features")
    try:
        features = np.asarray(X, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric features") from exc
    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional array")
    if not np.all(np.isfinite(features)):
        raise ValueError(f"{name} must contain only finite values")
    return features


class Pipeline:
    """Chain fitted feature transformers with a final predictive estimator.

    Intermediate steps implement fit(X) and transform(X); the final step
    implements fit(X, y) and predict(X). Every transformer is fitted only on
    the data passed to Pipeline.fit, so preprocessing can safely run inside
    cross-validation.

    Step objects are deep-copied before fitting. A failed fit leaves a previous
    fitted pipeline unchanged. Inspect fitted copies through named_steps.
    """

    def __init__(self, steps):
        """Create a pipeline from an ordered sequence of (name, component) pairs."""
        if not isinstance(steps, (list, tuple)) or not steps:
            raise ValueError("steps must be a non-empty list or tuple")

        normalized = []
        names = set()
        for step in steps:
            if not isinstance(step, (list, tuple)) or len(step) != 2:
                raise ValueError("each step must be a (name, component) pair")
            name, component = step
            if (
                not isinstance(name, str)
                or not name.isidentifier()
                or name.startswith("_")
                or "__" in name
                or name in {"steps", "named_steps"}
            ):
                raise ValueError("step names must be public Python identifiers")
            if name in names:
                raise ValueError(f"step names must be unique: {name}")
            if component is None:
                raise ValueError(f"step {name!r} cannot be None")
            names.add(name)
            normalized.append((name, component))

        for name, transformer in normalized[:-1]:
            if not callable(getattr(transformer, "fit", None)) or not callable(
                getattr(transformer, "transform", None)
            ):
                raise ValueError(
                    f"intermediate step {name!r} must provide fit and transform methods"
                )

        final_name, estimator = normalized[-1]
        if not callable(getattr(estimator, "fit", None)) or not callable(
            getattr(estimator, "predict", None)
        ):
            raise ValueError(
                f"final step {final_name!r} must provide fit and predict methods"
            )

        self.steps = normalized
        self.n_features_in_ = None
        self._is_fitted = False

    @property
    def named_steps(self):
        """Return the pipeline components by their step names."""
        return dict(self.steps)

    def get_params(self, deep=True):
        """Return constructor parameters, including nested step parameters."""
        if not isinstance(deep, (bool, np.bool_)):
            raise ValueError("deep must be a boolean")
        parameters = {"steps": self.steps}
        if deep:
            for name, component in self.steps:
                parameters[name] = component
                getter = getattr(component, "get_params", None)
                if callable(getter):
                    try:
                        nested = getter(deep=True)
                    except TypeError:
                        nested = getter()
                else:
                    try:
                        signature = inspect.signature(type(component).__init__)
                    except (TypeError, ValueError):
                        nested = {}
                    else:
                        nested = {
                            key: getattr(component, key)
                            for key, item in signature.parameters.items()
                            if key != "self"
                            and item.kind not in (
                                inspect.Parameter.VAR_POSITIONAL,
                                inspect.Parameter.VAR_KEYWORD,
                            )
                            and hasattr(component, key)
                        }
                for key, value in nested.items():
                    parameters[f"{name}__{key}"] = value
        return parameters

    @staticmethod
    def _component_with_params(component, parameters):
        getter = getattr(component, "get_params", None)
        setter = getattr(component, "set_params", None)
        if callable(getter) and callable(setter):
            candidate = deepcopy(component)
            candidate.set_params(**parameters)
            return candidate

        try:
            signature = inspect.signature(type(component).__init__)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "nested component parameters must be inspectable or expose get_params/set_params"
            ) from exc

        constructor_parameters = {}
        for name, item in signature.parameters.items():
            if name == "self" or item.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if hasattr(component, name):
                constructor_parameters[name] = getattr(component, name)

        unknown = set(parameters) - set(constructor_parameters)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown component parameter(s): {names}")
        constructor_parameters.update(parameters)
        try:
            return type(component)(**constructor_parameters)
        except (TypeError, ValueError) as exc:
            raise ValueError("could not construct component with requested parameters") from exc

    def set_params(self, **parameters):
        """Set pipeline steps or nested parameters using step__parameter names."""
        if not parameters:
            return self

        available = self.get_params(deep=True)
        unknown = set(parameters) - set(available)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown pipeline parameter(s): {names}")

        replacement_steps = Pipeline(parameters.get("steps", self.steps)).steps
        components = dict(replacement_steps)
        for key, value in parameters.items():
            if key == "steps":
                continue
            if "__" in key:
                step_name, nested_name = key.split("__", 1)
                if step_name not in components:
                    raise ValueError(f"unknown pipeline step: {step_name!r}")
                components[step_name] = self._component_with_params(
                    components[step_name], {nested_name: value}
                )
            else:
                if key not in components:
                    raise ValueError(f"unknown pipeline step: {key!r}")
                components[key] = value

        candidate = Pipeline(
            [(name, components[name]) for name, _ in replacement_steps]
        )
        self.steps = candidate.steps
        self.n_features_in_ = None
        self._is_fitted = False
        return self

    @property
    def classes_(self):
        """Expose the final estimator's classes when it defines them."""
        self._check_is_fitted()
        estimator = self.steps[-1][1]
        if not hasattr(estimator, "classes_"):
            raise AttributeError("the final estimator does not expose classes_")
        return estimator.classes_

    def _check_is_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("Call fit before prediction")

    @staticmethod
    def _validate_transformed_output(X, n_samples, step_name):
        transformed = _validate_feature_matrix(
            X, name=f"output of transformer {step_name!r}"
        )
        if transformed.shape[0] != n_samples:
            raise ValueError(
                f"transformer {step_name!r} must preserve the number of samples"
            )
        return transformed

    def fit(self, X, y):
        """Fit preprocessing on training rows, then fit the final estimator.

        Fitted components are committed only after every step succeeds. The
        original objects passed to the constructor are not mutated.
        """
        features = _validate_feature_matrix(X)
        try:
            targets = np.asarray(y)
        except (TypeError, ValueError) as exc:
            raise ValueError("y must be a rectangular target array") from exc
        if targets.ndim == 0 or targets.shape[0] != features.shape[0]:
            raise ValueError("X and y must contain the same number of samples")

        fitted_steps = deepcopy(self.steps)
        transformed = features
        for name, transformer in fitted_steps[:-1]:
            fit_transform = getattr(transformer, "fit_transform", None)
            if callable(fit_transform):
                transformed = fit_transform(transformed)
            else:
                transformer.fit(transformed)
                transformed = transformer.transform(transformed)
            transformed = self._validate_transformed_output(
                transformed, features.shape[0], name
            )

        fitted_steps[-1][1].fit(transformed, targets)
        self.steps = fitted_steps
        self.n_features_in_ = features.shape[1]
        self._is_fitted = True
        return self

    def _transform_features(self, X):
        self._check_is_fitted()
        transformed = _validate_feature_matrix(X)
        if transformed.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of features used in fit")

        n_samples = transformed.shape[0]
        for name, transformer in self.steps[:-1]:
            transformed = transformer.transform(transformed)
            transformed = self._validate_transformed_output(
                transformed, n_samples, name
            )
        return transformed

    def predict(self, X):
        """Transform features through intermediate steps and predict."""
        transformed = self._transform_features(X)
        return self.steps[-1][1].predict(transformed)

    def predict_proba(self, X):
        """Delegate probability prediction when supported by the estimator."""
        transformed = self._transform_features(X)
        method = getattr(self.steps[-1][1], "predict_proba", None)
        if not callable(method):
            raise AttributeError("the final estimator does not provide predict_proba")
        return method(transformed)
