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

from copy import deepcopy


_ROW_SCOPE = {
    "classification": ("validation", "validation_rows"),
    "regression": ("validation", "validation_rows"),
    "clustering": ("clustered dataset including noise", "rows"),
    "association": ("transactions", "transactions"),
    "profiling": ("profiled dataset", "rows"),
    "aggregation": ("aggregated dataset", "source_rows"),
    "distribution": ("profiled dataset", "source_rows"),
}


def build_report(
    evaluation, *, goal, dataset, inputs, target=None, target_unit=None,
    previous_attempts=(),
):
    """Attach run context and chronological attempt history for the reasoning model.

    Supply one compact, JSON-ready record per earlier attempt. Include what was
    tried and its outcome, such as a key metric, why it fell short, or the error
    if the attempt failed before evaluation. For example::

        {"model": "ridge", "hyperparameters": {"alpha": 1},
         "outcome": "MAE 7.2 m exceeded the 5 m goal"}
    """
    task = evaluation["task"]

    if task not in _ROW_SCOPE:
        raise ValueError(f"Unsupported report task: {task}")
    if not goal.strip() or not dataset.strip():
        raise ValueError("Supply the user's goal and dataset name.")
    if not inputs:
        raise ValueError("Supply the input columns used by the mining tool.")
    if task in ("classification", "regression") and not target:
        raise ValueError("A supervised report requires the target column.")

    scope, count_key = _ROW_SCOPE[task]
    context = {
        "dataset": dataset,
        "inputs": deepcopy(inputs),
        "population": scope,
        "count": evaluation[count_key],
    }

    if target is not None:
        context["target"] = target
    if target_unit is not None:
        context["target_unit"] = target_unit

    return {
        "goal": goal,
        "context": context,
        "previous_attempts": deepcopy(list(previous_attempts)),
        "evaluation": deepcopy(evaluation),
    }
