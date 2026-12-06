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

"""Compute grouped summary tables from registered datasets."""

from contextlib import closing
from datetime import date, time, timedelta
from math import isfinite

import numpy as np
import pandas as pd

from .loader import iter_dataset


_INTERVALS = {"day": "D", "week": "W-SUN", "month": "M", "quarter": "Q", "year": "Y"}
_NUMERIC_OPERATIONS = {"sum", "mean", "median", "min", "max", "std", "count_if"}
_COMPARISONS = {"gt": "gt", "gte": "ge", "lt": "lt", "lte": "le", "eq": "eq", "ne": "ne"}
_CALENDAR_GROUPS = {"weekday", "day_type"}
_METRIC_OPERATIONS = _NUMERIC_OPERATIONS | {"count", "row_share"}


def _validate_metrics(metrics, group_by):
    if not isinstance(metrics, list) or not metrics:
        raise ValueError("metrics must be a nonempty list.")

    names = set(group_by)
    for metric in metrics:
        if not isinstance(metric, dict) or not {"name", "operation"} <= metric.keys():
            raise ValueError("Each metric needs a name and operation.")
        if extra := metric.keys() - {"name", "operation", "column", "condition"}:
            raise ValueError(f"Unknown metric fields: {sorted(extra)}. Use condition for count_if.")
        name, operation = metric["name"], metric["operation"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Metric names must be nonempty and unique across the output.")
        if not isinstance(operation, str) or operation not in _METRIC_OPERATIONS:
            raise ValueError("Choose count, sum, mean, median, min, max, std, count_if, or row_share.")
        if "column" in metric:
            if not isinstance(metric["column"], str) or not metric["column"]:
                raise ValueError("A metric column must be a nonempty column name.")
        elif operation not in {"count", "row_share"}:
            raise ValueError(f"{operation} needs a column.")
        if operation == "row_share" and "column" in metric:
            raise ValueError("row_share counts rows and does not take a column.")
        condition = metric.get("condition")
        if operation == "count_if":
            if (not isinstance(condition, dict) or set(condition) != {"operator", "value"}
                    or not isinstance(condition["operator"], str) or condition["operator"] not in _COMPARISONS
                    or type(condition["value"]) not in (int, float)
                    or (isinstance(condition["value"], float) and not isfinite(condition["value"]))):
                raise ValueError("count_if needs a finite numeric condition value and operator: gt, gte, lt, lte, eq, or ne.")
        elif "condition" in metric:
            raise ValueError("Only count_if accepts a condition.")
        names.add(name)


def _bucket_dates(values, bucket):
    if pd.api.types.is_numeric_dtype(values) and values.notna().any():
        raise ValueError("time_bucket requires dates or date strings. Omit time_bucket to group existing numeric codes.")
    dates = pd.to_datetime(
        values, format=bucket.get("format", "ISO8601"), errors="coerce", utc=True,
    )
    if (dates.isna() & values.notna()).any():
        raise ValueError(
            f"Column {bucket['column']!r} contains invalid dates. Supply a matching date format."
        )
    if bucket["interval"] in _CALENDAR_GROUPS:
        day = dates.dt.dayofweek
        if bucket["interval"] == "weekday":
            return day.astype("Int64")
        return day.map(dict.fromkeys(range(5), "Weekday") | {5: "Weekend", 6: "Weekend"})
    return (
        dates.dt.tz_localize(None)
        .dt.to_period(_INTERVALS[bucket["interval"]])
        .dt.start_time.dt.strftime("%Y-%m-%d")
    )


def _sum(values):
    if pd.api.types.is_integer_dtype(values):
        present = values.dropna()
        # Fixed-width integer sums can wrap even when each input is valid.
        return pd.NA if present.empty else sum(map(int, present))
    return values.sum(min_count=1)


def _json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return pd.Timedelta(value).isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not isfinite(value):
        raise ValueError("An aggregation produced a non-finite result.")
    return value


def aggregate_dataset(
    storage_dir, dataset_id, *, group_by, metrics, time_bucket=None,
    sort_by=None, descending=False,
):
    """Return a JSON-ready table with one row per group.

    An empty group_by computes one dataset-wide row. Missing keys form their
    own group. Time labels are UTC period starts, weekday codes, or day types.
    Numeric reducers skip missing values. Standard deviation is sample std.
    """
    if (
        not isinstance(group_by, list)
        or any(not isinstance(name, str) or not name for name in group_by)
        or len(set(group_by)) != len(group_by)
    ):
        raise ValueError("group_by must be a list of unique column names.")
    _validate_metrics(metrics, group_by)
    names = [metric["name"] for metric in metrics]
    if sort_by is not None and (not isinstance(sort_by, str) or sort_by not in group_by + names):
        raise ValueError("sort_by must name a group_by column or output metric.")
    if not isinstance(descending, bool):
        raise ValueError("descending must be a boolean.")
    if time_bucket is not None and (
        not isinstance(time_bucket, dict)
        or not {"column", "interval"} <= time_bucket.keys()
        or time_bucket.keys() - {"column", "interval", "format"}
        or time_bucket["column"] not in group_by
        or not isinstance(time_bucket["interval"], str)
        or time_bucket["interval"] not in _INTERVALS.keys() | _CALENDAR_GROUPS
        or ("format" in time_bucket and (
            not isinstance(time_bucket["format"], str) or not time_bucket["format"]
        ))
    ):
        raise ValueError("time_bucket needs a group_by column, a supported interval, and optional format.")

    selected = list(dict.fromkeys(
        group_by + [metric["column"] for metric in metrics if "column" in metric]
    ))
    with closing(iter_dataset(storage_dir, dataset_id)) as batches:
        first = next(batches)
        missing = [column for column in selected if column not in first]
        if missing:
            raise ValueError(f"Unknown aggregation columns: {missing}")
        # A single source column is enough to count rows without any named inputs.
        selected = selected or [first.columns[0]]
        frame = pd.concat(
            [first[selected], *(batch[selected] for batch in batches)],
            ignore_index=True,
        )

    numeric = {}
    for metric in metrics:
        if metric["operation"] in _NUMERIC_OPERATIONS:
            column = metric["column"]
            if column in numeric:
                continue
            values = frame[column]
            converted = pd.to_numeric(values, errors="coerce")
            if pd.api.types.is_bool_dtype(values) or (converted.isna() & values.notna()).any():
                raise ValueError(f"Column {column!r} contains nonnumeric values.")
            if not np.isfinite(converted.dropna()).all():
                raise ValueError(f"Column {column!r} contains non-finite values.")
            numeric[column] = converted

    keys = [frame[column] for column in group_by]
    if time_bucket is not None:
        date_column = time_bucket["column"]
        keys[group_by.index(date_column)] = _bucket_dates(frame[date_column], time_bucket)

    result_columns = {}
    for metric in metrics:
        operation = metric["operation"]
        column = metric.get("column")
        values = numeric[column] if operation in _NUMERIC_OPERATIONS else frame[
            column if column is not None else selected[0]
        ]
        reducer = _sum if operation == "sum" else operation
        if operation == "count_if":
            condition = metric["condition"]
            values = (values.notna() & getattr(values, _COMPARISONS[condition["operator"]])(condition["value"]))
            reducer = "sum"
        if column is None:
            reducer = "size"
        if keys:
            value = values.groupby(keys, sort=False, dropna=False).agg(reducer)
        else:
            total = values.size if reducer == "size" else values.agg(reducer)
            value = pd.Series([total])
        if operation == "row_share":
            value = value / len(frame) if len(frame) else value.astype(float)
        result_columns[metric["name"]] = value

    table = pd.DataFrame(result_columns)
    if group_by:
        table = table.reset_index(names=group_by)
    if sort_by is not None:
        table = table.sort_values(sort_by, ascending=not descending, kind="stable")
    elif time_bucket is not None:
        table = table.sort_values(time_bucket["column"], kind="stable")

    columns = group_by + names
    return {
        "source_rows": len(frame),
        "group_count": len(table),
        "group_by": group_by.copy(),
        "time_bucket": time_bucket.copy() if time_bucket is not None else None,
        "metrics": [metric.copy() for metric in metrics],
        "columns": columns,
        "rows": [
            dict(zip(columns, map(_json_value, row)))
            for row in table.itertuples(index=False, name=None)
        ],
    }
