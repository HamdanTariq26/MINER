#   Copyright 2026 Hamdan Tariq, Nawal Fatima, Toaseen Arif
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ._supervised import load_partition, resolve_parameters


# Regression models with their default parameters
REGRESSORS = {
    "linear_regression": {
        "estimator": LinearRegression,
        "parameters": {
            "fit_intercept": {"default": True, "choices": (True, False)},
        },
    },
    "ridge": {
        "estimator": Ridge,
        "parameters": {
            "alpha": {"default": 1.0, "exclusive_minimum": 0.0},
        },
    },
    "random_forest": {
        "estimator": RandomForestRegressor,
        "parameters": {
            "n_estimators": {"default": 100, "minimum": 1},
            "max_depth": {"default": None, "minimum": 1},
            "min_samples_leaf": {"default": 1, "minimum": 1},
        },
    },
}


# Convert target values to numbers and check for invalid values
def _numeric_target(target, partition):
    values = pd.to_numeric(target, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"The {partition} target must contain finite numbers.")
    return values


# Calculate MAE, RMSE and R2 score
def _metrics(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) >= 2 else None,
    }


# Train and evaluate the selected regression model
def train_regressor(
    storage_dir,
    dataset_id,
    split_id,
    preprocessor_id,
    *,
    model,
    hyperparameters=None,
    seed=42,
):
    # Check if the selected model is supported
    if model not in REGRESSORS:
        raise ValueError(f"Choose a regressor from {sorted(REGRESSORS)}")

    # Get model parameters
    definition = REGRESSORS[model]
    supplied = {} if hyperparameters is None else hyperparameters
    parameters = resolve_parameters(definition["parameters"], supplied)

    # Initialize model and set seed for random forest
    estimator_options = parameters.copy()
    if model == "random_forest":
        estimator_options["random_state"] = seed
    estimator = definition["estimator"](**estimator_options)

    # Load training and validation data
    source = (storage_dir, dataset_id, split_id, preprocessor_id)
    x_train, y_train = load_partition(*source, "train")
    x_validation, y_validation = load_partition(*source, "validation")

    # Validate target values
    y_train = _numeric_target(y_train, "train")
    y_validation = _numeric_target(y_validation, "validation")

    # Train the model and predict validation values
    estimator.fit(x_train, y_train)
    predictions = estimator.predict(x_validation)

    # Use the training mean as the baseline prediction
    baseline_prediction = float(y_train.mean())
    baseline_predictions = np.full(len(y_validation), baseline_prediction)

    # Return trained model and evaluation results
    return estimator, {
        "model": model,
        "hyperparameters": parameters,
        "seed": seed,
        "training_rows": len(y_train),
        "validation_rows": len(y_validation),
        "training_metrics": _metrics(y_train, estimator.predict(x_train)),
        "training_baseline": _metrics(y_train, np.full(len(y_train), baseline_prediction)),
        "baseline_prediction": baseline_prediction,
        "metrics": _metrics(y_validation, predictions),
        "baseline": _metrics(y_validation, baseline_predictions),
    }