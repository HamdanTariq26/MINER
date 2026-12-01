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

import pytest

from src.data_mining.evaluation import evaluate_result


BASE = {"model": "example", "hyperparameters": {}}


def test_classification_gains_and_reserved_label():
    result = {
        **BASE,
        "validation_rows": 10,
        "metrics": {
            "accuracy": 0.8,
            "balanced_accuracy": 0.4,
            "classification_report": {
                "per_class": {"accuracy": {"recall": 0.5, "support": 2.0}},
                "summary": {"accuracy": 0.8},
            },
        },
        "baseline": {"accuracy": 0.6, "balanced_accuracy": 0.5},
    }

    summary = evaluate_result("classification", result)

    assert summary["gain_percentage_points"] == pytest.approx(
        {"accuracy": 20, "balanced_accuracy": -10}
    )
    assert summary["per_class"] == {"accuracy": {"recall": 0.5, "support": 2}}

    result["metrics"]["classification_report"] = {
        "0": {"recall": 1.0, "support": 8},
        "accuracy": 0.8,
        "macro avg": {"recall": 0.5, "support": 10},
    }
    assert set(evaluate_result("classification", result)["per_class"]) == {"0"}


def test_regression_preserves_undefined_r2_and_signed_reductions():
    result = {
        **BASE,
        "validation_rows": 1,
        "metrics": {"mae": 2.0, "rmse": 2.0, "r2": None},
        "baseline": {"mae": 1.0, "rmse": 1.0, "r2": None},
    }

    summary = evaluate_result("regression", result)

    assert summary["error_reduction"] == {"mae": -1, "rmse": -1}
    assert summary["metrics"]["r2"] is None


@pytest.mark.parametrize(
    "score, noise, sample_size",
    [(None, 6000, 0), (0.5, 500, 5000)],
)
def test_clustering_accounts_for_noise_and_sampling(score, noise, sample_size):
    result = {
        **BASE,
        "rows": 6000,
        "noise_rows": noise,
        "silhouette": score,
        "n_clusters": 0 if score is None else 2,
        "cluster_sizes": {} if score is None else {"0": 2500, "1": 3000},
    }

    summary = evaluate_result("clustering", result)

    assert summary["silhouette_rows"] == sample_size
    assert summary["noise_percentage"] == pytest.approx(100 * noise / 6000)

    result["silhouette_rows"] = 0 if score is None else 4000
    assert evaluate_result("clustering", result)["silhouette_rows"] == result["silhouette_rows"]


@pytest.mark.parametrize("count", [0, 12])
def test_association_keeps_thresholds_and_limits_display(count):
    rules = [
        {
            "antecedents": [str(i)],
            "consequents": ["x"],
            "lift": 20 - i,
            "confidence": 0.8,
            "support": 0.1,
        }
        for i in range(count)
    ]
    result = {
        **BASE,
        "transactions": 100,
        "unique_items": 18,
        "itemsets": [],
        "rules": rules,
        "hyperparameters": {"min_support": 0.1},
    }

    summary = evaluate_result("association", result)

    assert summary["rule_count"] == count
    assert summary["top_rules"] == rules[:10]
    assert summary["hyperparameters"] == {"min_support": 0.1}


def test_rejects_wrong_result_type_or_task():
    with pytest.raises(ValueError, match="result dictionary"):
        evaluate_result("regression", (object(), {}))

    with pytest.raises(ValueError, match="evaluation task"):
        evaluate_result("unknown", {})

    with pytest.raises(ValueError, match="missing field"):
        evaluate_result("regression", BASE)