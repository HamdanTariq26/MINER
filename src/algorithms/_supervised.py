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

from collections.abc import Mapping

import pandas as pd

from math import isfinite
from numbers import Integral, Real


from src.data_mining.preprocessing import iter_preprocessed_partition


def resolve_parameters(spec, supplied):
    if not isinstance(supplied, Mapping):
        raise ValueError("hyperparameters must be a mapping of parameter names to values")
    if any(not isinstance(name, str) for name in supplied):
        raise ValueError("hyperparameter names must be strings")

    unknown = supplied.keys() - spec.keys()
    if unknown:
        raise ValueError(f"Unsupported hyperparameters: {sorted(unknown)}")

    resolved = {}
    for name, rule in spec.items():
        value = supplied.get(name, rule["default"])

        if isinstance(rule["default"], bool) and not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")

        if "choices" in rule:
            if value not in rule["choices"]:
                raise ValueError(f"{name} must be one of {rule['choices']}")

        if "choices" in rule:
            if value not in rule["choices"]:
                raise ValueError(f"{name} must be one of {rule['choices']}")
        elif value is None and rule["default"] is None:
            pass
        elif "exclusive_minimum" in rule:
            minimum = rule["exclusive_minimum"]
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
                or value <= minimum
            ):
                raise ValueError(f"{name} must be a finite number > {minimum}")
            value = float(value)
        elif (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < rule["minimum"]
        ):
            raise ValueError(f"{name} must be an integer >= {rule['minimum']}")

        resolved[name] = value

    return resolved


def load_partition(storage_dir, dataset_id, split_id, preprocessor_id, partition):
    features = []
    labels = []

    for x, y in iter_preprocessed_partition(
        storage_dir, dataset_id, split_id, preprocessor_id, partition
    ):
        if y is None:
            raise ValueError("Classification requires a target column.")
        if len(x) != len(y):
            raise ValueError(f"Feature and target counts differ in {partition}.")
        if len(x):
            features.append(x)
            labels.append(y)

    if not features:
        raise ValueError(f"The {partition} partition is empty.")

    x = pd.concat(features, ignore_index=True)
    y = pd.concat(labels, ignore_index=True)
    if y.isna().any():
        raise ValueError(f"The {partition} partition contains missing labels.")

    return x, y