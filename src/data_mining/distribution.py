"""Measure numeric distributions on a registered dataset in bounded memory."""

from contextlib import closing

import numpy as np
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from .loader import iter_dataset


def histogram_dataset(storage_dir, dataset_id, *, columns, bins=16):
    """Count finite numeric values in equal-width bins over each column's observed range."""
    if not isinstance(columns, list) or not columns or any(not isinstance(name, str) for name in columns):
        raise ValueError("Choose a nonempty list of numeric column names.")
    if len(set(columns)) != len(columns):
        raise ValueError("Histogram columns must be distinct.")
    if type(bins) is not int or not 2 <= bins <= 100:
        raise ValueError("Choose between 2 and 100 histogram bins.")

    bounds = {name: [float("inf"), float("-inf")] for name in columns}
    counts = dict.fromkeys(columns, 0)
    source_rows = 0

    def finite(series):
        values = series.to_numpy(dtype=float, na_value=np.nan)
        return values[np.isfinite(values)]

    with closing(iter_dataset(storage_dir, dataset_id)) as batches:
        for frame in batches:
            unknown = [name for name in columns if name not in frame]
            if unknown:
                raise ValueError(f"Unknown histogram columns: {unknown}.")
            source_rows += len(frame)
            for name in columns:
                series = frame[name]
                if not is_numeric_dtype(series) or is_bool_dtype(series):
                    raise ValueError(f"Histogram column {name!r} must be numeric.")
                values = finite(series)
                if values.size:
                    low, high = bounds[name]
                    bounds[name] = [min(low, float(values.min())), max(high, float(values.max()))]
                    counts[name] += int(values.size)

    edges = {}
    tallies = {}
    for name, (low, high) in bounds.items():
        if counts[name] and low < high:
            fraction = np.linspace(0, 1, bins + 1)
            edges[name] = np.unique(low * (1 - fraction) + high * fraction)
            tallies[name] = np.zeros(len(edges[name]) - 1, dtype=np.int64)

    if edges:
        with closing(iter_dataset(storage_dir, dataset_id)) as batches:
            for frame in batches:
                for name, limits in edges.items():
                    tallies[name] += np.histogram(finite(frame[name]), bins=limits)[0]

    distributions = []
    for name in columns:
        if name in edges:
            limits = edges[name]
            rows = [
                {"lower": float(limits[index]), "upper": float(limits[index + 1]), "count": int(count)}
                for index, count in enumerate(tallies[name])
            ]
        elif counts[name]:
            value = bounds[name][0]
            rows = [{"lower": value, "upper": value, "count": counts[name]}]
        else:
            rows = []
        distributions.append({
            "column": name, "finite_rows": counts[name],
            "excluded_rows": source_rows - counts[name], "rows": rows,
        })

    return {"source_rows": source_rows, "distributions": distributions,
            "intervals": "Lower-inclusive, upper-exclusive except the final bin (both inclusive)."}
