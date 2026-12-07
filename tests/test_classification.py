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

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from src.algorithms import _supervised
from src.algorithms import classification


@pytest.fixture
def partitions(monkeypatch):
    batches = {
        "train": [
            ([-4, -3, -2, -1], [0, 0, 0, 0]),
            ([1, 2], [1, 1]),
        ],
        "validation": [
            ([-2, 1], [0, 1]),
            ([2, 3], [1, 1]),
        ],
    }
    reads = []

    def iter_batches(storage_dir, dataset_id, split_id, preprocessor_id, partition):
        reads.append(partition)
        for features, labels in batches[partition]:
            yield pd.DataFrame({"feature": features}), pd.Series(labels)

    monkeypatch.setattr(_supervised, "iter_preprocessed_partition", iter_batches)
    return reads


@pytest.mark.parametrize(
    "model, estimator_type, hyperparameters",
    [
        ("decision_tree", DecisionTreeClassifier, {"max_depth": 2}),
        ("random_forest", RandomForestClassifier, {"n_estimators": 25}),
        ("svm", LinearSVC, {"C": 0.75}),
        ("logistic_regression", LogisticRegression, {"C": 0.75}),
    ],
)
def test_train_classifier(tmp_path, partitions, model, estimator_type, hyperparameters):
    estimator, result = classification.train_classifier(
        tmp_path,
        "dataset",
        "split",
        "preprocessor",
        model=model,
        hyperparameters=hyperparameters,
    )

    assert isinstance(estimator, estimator_type)
    assert partitions == ["train", "validation"]
    assert result["model"] == model
    assert result["training_rows"] == 6
    assert result["validation_rows"] == 4

    for name, value in hyperparameters.items():
        assert estimator.get_params()[name] == value
        assert result["hyperparameters"][name] == value

    assert result["metrics"]["accuracy"] == pytest.approx(1.0)
    assert result["metrics"]["balanced_accuracy"] == pytest.approx(1.0)
    assert result["metrics"]["classification_report"]["per_class"]["1"]["support"] == 3
    assert result["baseline"]["accuracy"] == pytest.approx(0.25)
    assert result["baseline"]["balanced_accuracy"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "model, hyperparameters, error",
    [
        ("unknown", {}, "Choose a classifier"),
        ("decision_tree", {"max_depth": 0}, "max_depth"),
        ("random_forest", {"n_estimators": True}, "n_estimators"),
        ("svm", {"kernel": "rbf"}, "Unsupported hyperparameters"),
        ("svm", {"C": 0}, "C must be a finite number"),
        ("logistic_regression", {"C": float("inf")}, "C must be a finite number"),
        ("logistic_regression", {"tol": -0.1}, "tol must be a finite number"),
    ],
)
def test_rejects_invalid_model_configuration(
    tmp_path, partitions, model, hyperparameters, error
):
    with pytest.raises(ValueError, match=error):
        classification.train_classifier(
            tmp_path,
            "dataset",
            "split",
            "preprocessor",
            model=model,
            hyperparameters=hyperparameters,
        )

    assert partitions == []

def test_class_names_can_match_summary_keys():
    labels = ["accuracy", "macro avg", "weighted avg", "class_0"]
    report = classification._classification_report(labels, labels)
    assert set(report["per_class"]) == set(labels)
    assert all(row["support"] == 1 for row in report["per_class"].values())
    assert report["summary"]["accuracy"] == 1.0
    assert report["summary"]["macro avg"]["support"] == 4
