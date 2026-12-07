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

from src.algorithms import _supervised
from src.algorithms.regression import train_regressor
from src.data_mining import evaluation
from src.data_mining.reasoning_loop import run_miner


@pytest.fixture
def batches(monkeypatch):
    targets = {
        "train": [1.0, 3.0, 5.0, 7.0],
        "validation": [3.0, 5.0],
    }

    def iter_batches(storage, dataset, split, preprocessor, partition):
        features = [0, 1, 2, 3] if partition == "train" else [1, 2]
        yield pd.DataFrame({"x": features}), pd.Series(targets[partition])

    monkeypatch.setattr(_supervised, "iter_preprocessed_partition", iter_batches)
    return targets


@pytest.mark.parametrize(
    "model, parameters",
    [
        ("linear_regression", {}),
        ("ridge", {"alpha": 0.5}),
        ("random_forest", {"n_estimators": 25}),
    ],
)
def test_train_regressor(tmp_path, batches, model, parameters):
    estimator, result = train_regressor(
        tmp_path, "dataset", "split", "plan",
        model=model, hyperparameters=parameters,
    )

    assert result["model"] == model
    assert result["training_rows"] == 4
    assert result["validation_rows"] == 2
    assert result["baseline"]["mae"] == pytest.approx(1.0)
    assert result["baseline"]["rmse"] == pytest.approx(1.0)
    assert result["baseline"]["r2"] == pytest.approx(0.0)
    assert all(value is not None for value in result["metrics"].values())

    for name, value in parameters.items():
        assert estimator.get_params()[name] == value

    if model == "linear_regression":
        assert result["metrics"]["mae"] == pytest.approx(0.0)
        assert result["metrics"]["rmse"] == pytest.approx(0.0)
        assert result["metrics"]["r2"] == pytest.approx(1.0)


def test_rejects_nonnumeric_target(tmp_path, batches):
    batches["validation"][0] = "invalid"

    with pytest.raises(ValueError, match="validation target must contain finite numbers"):
        train_regressor(
            tmp_path, "dataset", "split", "plan", model="linear_regression"
        )


@pytest.mark.parametrize(
    "model, parameters, message",
    [
        ("ridge", {"alpha": 0}, "alpha"),
        ("linear_regression", {"fit_intercept": 1}, "fit_intercept"),
        ("random_forest", {"n_estimators": 0}, "n_estimators"),
    ],
)
def test_rejects_invalid_parameters(tmp_path, model, parameters, message):
    with pytest.raises(ValueError, match=message):
        train_regressor(
            tmp_path, "dataset", "split", "plan",
            model=model, hyperparameters=parameters,
        )

@pytest.mark.parametrize(
    "tool, models, metric",
    [
        ("train_regressor", ("ridge", "linear_regression"), "mae"),
        ("train_classifier", ("random_forest", "decision_tree"), "accuracy"),
    ],
)
@pytest.mark.parametrize("test_fraction", [0, 0.2])
def test_run_scores_only_selected_candidate_on_test(
    tmp_path, monkeypatch, tool, models, metric, test_fraction,
):
    source = tmp_path / "sample.csv"
    source.write_text(
        "x,y\n" + "".join(
            f"{x},{x % 2 if tool == 'train_classifier' else 2 * x + 1}\n"
            for x in range(30)
        ),
        encoding="utf-8",
    )
    test_reads = []
    load_partition = evaluation.load_partition

    def track_test(*args):
        test_reads.append(args[-1])
        return load_partition(*args)

    monkeypatch.setattr(evaluation, "load_partition", track_test)

    def decide(prompt, state):
        outputs = state["latest"]["outputs"]
        assert test_reads == []
        if "second" in outputs:
            for label in ("first", "second"):
                assert metric in outputs[label]["evaluation"]["training_metrics"]
                assert metric in outputs[label]["evaluation"]["metrics"]
            return {
                "action": "completed",
                "selected_attempt_id": outputs["second"]["attempt_id"],
                "goal_status": "met",
            }
        dataset_id = outputs["load"]["dataset_id"]
        split_ref = {"$ref": "split.split_id"}
        train_args = {
            "dataset_id": dataset_id,
            "split_id": split_ref,
            "preprocessor_id": {"$ref": "prep.preprocessor_id"},
        }
        return {"action": "run_tools", "steps": [
            {"id": "split", "tool": "split_dataset", "arguments": {
                "dataset_id": dataset_id, "target": "y", "strategy": "random",
                "fractions": {"train": 0.6, "validation": 0.4 - test_fraction, "test": test_fraction},
                "seed": 42,
            }},
            {"id": "prep", "tool": "fit_preprocessor", "arguments": {
                "dataset_id": dataset_id, "split_id": split_ref, "target": "y",
                "features": ["x"], "steps": [],
            }},
            {"id": "first", "tool": tool, "arguments": {**train_args, "model": models[0]}},
            {"id": "second", "tool": tool, "arguments": {**train_args, "model": models[1]}},
        ]}

    result = run_miner(
        decide, source=source, storage_dir=tmp_path / "artifacts",
        goal="Compare candidates", profile_first=True,
    )
    test = result["test_evaluation"]
    if test_fraction:
        assert test_reads == ["test"]
        assert test["attempt_id"] == result["selected_attempt_id"]
        assert test["partition"] == "test"
        assert test["status"] == "ok"
        assert test["rows"] == 6
        assert metric in test["metrics"] and metric in test["baseline"]
    else:
        assert test_reads == []
        assert test is None
