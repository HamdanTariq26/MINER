import pandas as pd
import pytest

from src.algorithms import _supervised
from src.algorithms.regression import train_regressor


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