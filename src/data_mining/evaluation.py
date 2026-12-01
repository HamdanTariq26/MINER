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

"""Summarize completed MINER runs using their recorded metrics."""

from collections.abc import Mapping


def _classification(result):
    metrics = result["metrics"]
    baseline = result["baseline"]
    names = ("accuracy", "balanced_accuracy")
    report = metrics["classification_report"]

    if set(report) == {"per_class", "summary"}:
        classes = report["per_class"]
    else:
        # Older reports stored class rows alongside sklearn's summary entries.
        classes = {
            label: row
            for label, row in report.items()
            if isinstance(row, dict)
            and label not in ("macro avg", "weighted avg", "micro avg", "samples avg")
        }

    return {
        "validation_rows": result["validation_rows"],
        "metrics": {name: metrics[name] for name in names},
        "baseline": {name: baseline[name] for name in names},
        "gain_percentage_points": {
            name: 100 * (metrics[name] - baseline[name]) for name in names
        },
        "per_class": {
            label: {"recall": row["recall"], "support": int(row["support"])}
            for label, row in classes.items()
        },
    }


def _regression(result):
    metrics = result["metrics"]
    baseline = result["baseline"]

    return {
        "validation_rows": result["validation_rows"],
        "metrics": {name: metrics[name] for name in ("mae", "rmse", "r2")},
        "baseline": {name: baseline[name] for name in ("mae", "rmse", "r2")},
        "error_reduction": {
            name: baseline[name] - metrics[name] for name in ("mae", "rmse")
        },
    }


def _clustering(result):
    rows = result["rows"]
    noise = result["noise_rows"]
    score = result["silhouette"]

    # Older clustering results used a fixed cap of 5,000 non-noise rows.
    legacy_sample_size = min(rows - noise, 5000) if score is not None else 0

    return {
        "rows": rows,
        "n_clusters": result["n_clusters"],
        "cluster_sizes": result["cluster_sizes"].copy(),
        "noise_rows": noise,
        "noise_percentage": 100 * noise / rows,
        "silhouette": score,
        "silhouette_rows": result.get("silhouette_rows", legacy_sample_size),
    }


def _association(result):
    # The miner orders rules by lift, confidence, support, then item names.
    return {
        "transactions": result["transactions"],
        "unique_items": result["unique_items"],
        "itemset_count": len(result["itemsets"]),
        "rule_count": len(result["rules"]),
        "top_rules": result["rules"][:10],
    }


_TASKS = {
    "classification": _classification,
    "regression": _regression,
    "clustering": _clustering,
    "association": _association,
}


def evaluate_result(task, result):
    """Return a JSON-ready summary of one mining tool's result dictionary."""
    if task not in _TASKS:
        raise ValueError(f"Choose an evaluation task from {sorted(_TASKS)}")
    if not isinstance(result, Mapping):
        raise ValueError("Pass the mining result dictionary.")

    try:
        return {
            "task": task,
            "model": result["model"],
            "hyperparameters": dict(result["hyperparameters"]),
            **_TASKS[task](result),
        }
    except KeyError as exc:
        raise ValueError(f"{task} result is missing field {exc.args[0]!r}") from exc