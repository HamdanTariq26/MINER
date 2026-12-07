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

from src.data_mining.report import build_report


@pytest.mark.parametrize(
    "task, key, scope",
    [
        ("classification", "validation_rows", "validation"),
        ("regression", "validation_rows", "validation"),
        ("clustering", "rows", "clustered dataset including noise"),
        ("association", "transactions", "transactions"),
    ],
)
def test_report_preserves_evaluation_and_scope(task, key, scope):
    evaluation = {
        "task": task,
        key: 100,
        "metrics": {"example": 0.25},
    }

    report = build_report(
        evaluation,
        goal="Explore the dataset",
        dataset="example",
        inputs={"features": ["x"]},
        target="y" if key == "validation_rows" else None,
    )

    assert report["context"]["population"] == scope
    assert report["context"]["count"] == 100
    assert report["previous_attempts"] == []
    assert report["evaluation"] == evaluation

    # A caller can modify the report without changing the original evaluation.
    report["evaluation"]["metrics"]["example"] = 0
    assert evaluation["metrics"]["example"] == 0.25


def test_report_keeps_prior_attempts_in_order():
    previous_attempts = [
        {"model": "ridge", "outcome": "MAE 7.2 m exceeded the 5 m goal"},
        {"model": "random_forest", "outcome": "Fitting timed out"},
    ]
    report = build_report(
        {"task": "regression", "validation_rows": 100},
        goal="Estimate elevation within 5 m MAE",
        dataset="roads",
        inputs={"features": ["longitude"]},
        target="altitude",
        previous_attempts=previous_attempts,
    )

    assert report["previous_attempts"] == previous_attempts
    report["previous_attempts"][0]["model"] = "other"
    assert previous_attempts[0]["model"] == "ridge"


def test_supervised_report_requires_target():
    with pytest.raises(ValueError, match="target"):
        build_report(
            {"task": "regression"},
            goal="Estimate elevation",
            dataset="roads",
            inputs={"features": ["longitude"]},
        )
