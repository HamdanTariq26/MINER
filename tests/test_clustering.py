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

from src.algorithms import clustering


@pytest.fixture
def dataset(monkeypatch):
    frame = pd.DataFrame({"x": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2, 25.0]})

    def iter_batches(storage_dir, dataset_id):
        yield frame.iloc[:3]
        yield frame.iloc[3:]

    monkeypatch.setattr(clustering, "iter_dataset", iter_batches)
    return frame


@pytest.mark.parametrize(
    "model, parameters, expected_noise",
    [
        ("kmeans", {"n_clusters": 2}, 0),
        ("agglomerative", {"n_clusters": 2, "linkage": "complete"}, 0),
        ("dbscan", {"eps": 0.25, "min_samples": 2}, 1),
    ],
)

def test_cluster_dataset(tmp_path, dataset, model, parameters, expected_noise):
    if model != "dbscan":
        dataset.drop(index=dataset.index[-1], inplace=True)
    result = clustering.cluster_dataset(
        tmp_path, "dataset",
        features=["x"], model=model, hyperparameters=parameters, scale=False,
    )

    labels = result["labels"]
    assert result["rows"] == len(dataset)
    assert result["n_clusters"] == 2
    assert result["noise_rows"] == expected_noise
    assert sum(result["cluster_sizes"].values()) + expected_noise == len(dataset)
    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:6])) == 1
    assert labels[0] != labels[3]
    assert 0 < result["silhouette"] <= 1

    if model == "dbscan":
        assert labels[-1] == -1


def test_dbscan_all_noise(tmp_path, dataset):
    result = clustering.cluster_dataset(
        tmp_path, "dataset",
        features=["x"], model="dbscan",
        hyperparameters={"eps": 0.01, "min_samples": 2}, scale=False,
    )

    assert result["n_clusters"] == 0
    assert result["labels"] == [-1] * len(dataset)
    assert result["silhouette"] is None


@pytest.mark.parametrize(
    "model, parameters, message",
    [
        ("kmeans", {"n_clusters": 8}, "cannot exceed"),
        ("agglomerative", {"linkage": "invalid"}, "linkage"),
        ("dbscan", {"eps": 0}, "eps"),
    ],
)
def test_rejects_invalid_parameters(tmp_path, dataset, model, parameters, message):
    with pytest.raises(ValueError, match=message):
        clustering.cluster_dataset(
            tmp_path, "dataset",
            features=["x"], model=model, hyperparameters=parameters,
        )


def test_rejects_missing_feature_values(tmp_path, dataset):
    dataset.loc[0, "x"] = float("nan")

    with pytest.raises(ValueError, match="finite numeric values"):
        clustering.cluster_dataset(
            tmp_path, "dataset", features=["x"], model="kmeans",
        )