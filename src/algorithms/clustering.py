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
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data_mining.loader import iter_dataset
from ._supervised import resolve_parameters


CLUSTERERS = {
    "kmeans": {
        "estimator": KMeans,
        "parameters": {
            "n_clusters": {"default": 3, "minimum": 2},
            "n_init": {"default": 10, "minimum": 1},
            "max_iter": {"default": 300, "minimum": 1},
        },
    },
    "agglomerative": {
        "estimator": AgglomerativeClustering,
        "parameters": {
            "n_clusters": {"default": 3, "minimum": 2},
            "linkage": {
                "default": "ward",
                "choices": ("ward", "complete", "average", "single"),
            },
        },
    },
    "dbscan": {
        "estimator": DBSCAN,
        "parameters": {
            "eps": {"default": 0.5, "exclusive_minimum": 0.0},
            "min_samples": {"default": 5, "minimum": 1},
        },
    },
}


def _load_features(storage_dir, dataset_id, features):
    batches = []
    for batch in iter_dataset(storage_dir, dataset_id):
        missing = [column for column in features if column not in batch.columns]
        if missing:
            raise ValueError(f"Unknown feature columns: {missing}")
        if not batch.empty:
            numeric = batch[features].apply(pd.to_numeric, errors="coerce")
            batches.append(numeric.to_numpy(dtype=float, na_value=np.nan))

    if not batches:
        raise ValueError("The dataset has no rows.")

    values = np.concatenate(batches)
    if not np.isfinite(values).all():
        raise ValueError("Selected features must contain finite numeric values.")
    if len(values) < 2:
        raise ValueError("Clustering requires at least two rows.")
    return values


def _silhouette(values, labels, seed):
    rows = np.flatnonzero(labels != -1)
    if len(rows) > 5_000:
        rows = np.random.default_rng(seed).choice(rows, size=5_000, replace=False)

    sample_labels = labels[rows]
    cluster_count = len(np.unique(sample_labels))
    if not 2 <= cluster_count < len(rows):
        return None, 0

    return float(silhouette_score(values[rows], sample_labels)), len(rows)


def cluster_dataset(
    storage_dir,
    dataset_id,
    *,
    features,
    model,
    hyperparameters=None,
    scale=True,
    seed=42,
):
    if model not in CLUSTERERS:
        raise ValueError(f"Choose a clustering model from {sorted(CLUSTERERS)}")
    if (
        not isinstance(features, list)
        or not features
        or any(not isinstance(column, str) or not column for column in features)
        or len(set(features)) != len(features)
    ):
        raise ValueError("Provide a nonempty list of unique feature column names.")
    if not isinstance(scale, bool):
        raise ValueError("scale must be a boolean.")

    definition = CLUSTERERS[model]
    supplied = {} if hyperparameters is None else hyperparameters
    parameters = resolve_parameters(definition["parameters"], supplied)

    values = _load_features(storage_dir, dataset_id, features)
    if parameters.get("n_clusters", 0) > len(values):
        raise ValueError("n_clusters cannot exceed the number of rows.")
    if scale:
        values = StandardScaler().fit_transform(values)

    options = parameters.copy()
    if model == "kmeans":
        options["random_state"] = seed
    estimator = definition["estimator"](**options)
    labels = estimator.fit_predict(values)

    cluster_ids, counts = np.unique(labels, return_counts=True)
    cluster_sizes = {
        str(label): int(count)
        for label, count in zip(cluster_ids, counts)
        if label != -1
    }

    score, scored_rows = _silhouette(values, labels, seed)

    return {
        "model": model,
        "hyperparameters": parameters,
        "features": features.copy(),
        "scaled": scale,
        "rows": len(labels),
        "n_clusters": len(cluster_sizes),
        "cluster_sizes": cluster_sizes,
        "noise_rows": int(np.count_nonzero(labels == -1)),
        "silhouette": score,
        "silhouette_rows": scored_rows,
        "labels": labels.tolist(),
    }