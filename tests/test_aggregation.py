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

import json

import pytest

from src.data_mining.aggregation import aggregate_dataset
from src.data_mining.loader import load_dataset
from src.data_mining.reasoning_loop import run_miner


@pytest.fixture
def dataset(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_text(
        "date,group,value\n"
        "01/02/2025,A,5\n"
        "01/01/2025,A,2\n"
        "15/01/2025,A,4\n"
        "18/01/2025,A,6\n"
        "20/01/2025,B,\n"
        ",B,10\n"
        "19/01/2025,,8\n",
        encoding="utf-8",
    )
    return source, load_dataset(source, tmp_path)["dataset_id"]


def test_date_and_category_aggregation(dataset, tmp_path):
    _, dataset_id = dataset
    numeric_operations = ("sum", "mean", "median", "min", "max", "std")
    result = aggregate_dataset(
        tmp_path,
        dataset_id,
        group_by=["date", "group"],
        time_bucket={"column": "date", "interval": "month", "format": "%d/%m/%Y"},
        metrics=[
            {"name": "rows", "operation": "count"},
            {"name": "observations", "operation": "count", "column": "value"},
            *[
                {"name": operation, "operation": operation, "column": "value"}
                for operation in numeric_operations
            ],
        ],
    )

    assert result["source_rows"] == 7
    assert result["group_count"] == 5
    january_a, january_b, january_missing, february, missing = result["rows"]
    assert january_a == {
        "date": "2025-01-01", "group": "A", "rows": 3, "observations": 3,
        "sum": 12, "mean": 4, "median": 4, "min": 2, "max": 6, "std": 2,
    }
    assert january_b["rows"] == 1 and january_b["observations"] == 0
    assert all(january_b[operation] is None for operation in numeric_operations)
    assert january_missing["group"] is None
    assert february["date"] == "2025-02-01" and february["std"] is None
    assert missing["date"] is None
    json.dumps(result, allow_nan=False)


def test_global_and_ranked_aggregation(dataset, tmp_path):
    _, dataset_id = dataset
    metric = {"name": "total", "operation": "sum", "column": "value"}
    result = aggregate_dataset(tmp_path, dataset_id, group_by=[], metrics=[metric])
    assert result["rows"] == [{"total": 35}]

    result = aggregate_dataset(
        tmp_path, dataset_id, group_by=["group"], metrics=[metric],
        sort_by="total", descending=True,
    )
    assert result["rows"] == [
        {"group": "A", "total": 17}, {"group": "B", "total": 10},
        {"group": None, "total": 8},
    ]


@pytest.mark.parametrize(
    "interval, expected",
    [
        ("day", "2025-04-07"),
        ("week", "2025-04-07"),
        ("month", "2025-04-01"),
        ("quarter", "2025-04-01"),
        ("year", "2025-01-01"),
    ],
)
def test_time_buckets_use_utc(tmp_path, interval, expected):
    source = tmp_path / "times.csv"
    source.write_text("time,label\n2025-04-06T23:30:00-04:00,example\n", encoding="utf-8")
    dataset_id = load_dataset(source, tmp_path)["dataset_id"]
    result = aggregate_dataset(
        tmp_path, dataset_id, group_by=["time"],
        metrics=[{"name": "rows", "operation": "count"}],
        time_bucket={"column": "time", "interval": interval},
    )
    assert result["rows"] == [{"time": expected, "rows": 1}]


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"group_by": ["missing"]}, "Unknown aggregation columns"),
        ({"group_by": ["group", "group"]}, "unique"),
        ({"group_by": ["date"], "time_bucket": {"column": "date", "interval": "month"}},
         "invalid dates"),
        ({"metrics": [{"name": "bad", "operation": "mean", "column": "group"}]},
         "nonnumeric"),
        ({"metrics": [{"name": "group", "operation": "count"}]}, "unique"),
    ],
)
def test_invalid_aggregation(dataset, tmp_path, arguments, message):
    _, dataset_id = dataset
    defaults = {"group_by": ["group"], "metrics": [{"name": "rows", "operation": "count"}]}
    with pytest.raises(ValueError, match=message):
        aggregate_dataset(tmp_path, dataset_id, **(defaults | arguments))


def test_empty_dataset_has_a_global_count(tmp_path):
    source = tmp_path / "empty.csv"
    source.write_text("date,value\n", encoding="utf-8")
    dataset_id = load_dataset(source, tmp_path)["dataset_id"]
    result = aggregate_dataset(
        tmp_path, dataset_id, group_by=[],
        metrics=[{"name": "rows", "operation": "count"}],
    )
    assert result["rows"] == [{"rows": 0}]


def test_integer_sum_does_not_wrap(tmp_path):
    source = tmp_path / "large.csv"
    source.write_text(
        "group,value\na,9000000000000000000\na,9000000000000000000\nb,\n",
        encoding="utf-8",
    )
    dataset_id = load_dataset(source, tmp_path)["dataset_id"]
    result = aggregate_dataset(
        tmp_path, dataset_id, group_by=["group"],
        metrics=[{"name": "total", "operation": "sum", "column": "value"}],
    )
    assert result["rows"] == [
        {"group": "a", "total": 18_000_000_000_000_000_000},
        {"group": "b", "total": None},
    ]


def test_reasoning_selects_full_aggregation_after_bounded_preview(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_text(
        "group,value\n" + "".join(f"g{index},{index}\n" for index in range(30)),
        encoding="utf-8",
    )

    def decide(prompt, state):
        assert "aggregate_dataset" in state["tools"]
        outputs = state["latest"]["outputs"]
        if "profile" in outputs:
            dataset_id = outputs["load"]["dataset_id"]
            return {"action": "run_tools", "steps": [{
                "id": "compare", "tool": "aggregate_dataset", "arguments": {
                    "dataset_id": dataset_id,
                    "group_by": ["group"],
                    "metrics": [{"name": "total", "operation": "sum", "column": "value"}],
                    "sort_by": "total",
                    "descending": True,
                },
            }]}

        comparison = outputs["compare"]
        assert comparison["rows_truncated"] and len(comparison["rows"]) == 24
        assert comparison["rows"][0] == {"group": "g29", "total": 29}
        return {"action": "completed", "selected_attempt_id": comparison["attempt_id"],
                "goal_status": "met"}

    result = run_miner(
        decide, source=source, storage_dir=tmp_path / "artifacts",
        goal="Rank groups by total value", profile_first=True, max_tool_turns=1,
    )
    assert result["selected_attempt_id"] == "attempt-2"
    assert result["report"]["evaluation"]["task"] == "aggregation"
    assert result["report"]["context"]["count"] == 30
    assert result["final_result"]["group_count"] == len(result["final_result"]["rows"]) == 30
    load, profile, aggregate = result["operations"]
    assert load["output"]["row_count"] == 30
    assert profile["output"]["dataset"]["rows"] == 30
    assert profile["attempt_id"] == "attempt-1"
    assert aggregate["attempt_id"] == result["selected_attempt_id"]
    assert aggregate["arguments"]["dataset_id"] == load["output"]["dataset_id"]
    assert aggregate["output"] == result["final_result"]
    assert "conclusion" not in result
    json.dumps(result, allow_nan=False)


def test_histogram_measures_numeric_columns_on_registered_data(tmp_path):
    from src.data_mining.distribution import histogram_dataset

    source = tmp_path / "measurements.csv"
    source.write_text("reading,constant,kind\n0,7,A\n2,7,A\n4,7,B\n,7,B\n", encoding="utf-8")
    dataset_id = load_dataset(source, tmp_path)["dataset_id"]
    result = histogram_dataset(tmp_path, dataset_id, columns=["reading", "constant"], bins=2)
    reading, constant = result["distributions"]
    assert result["source_rows"] == 4
    assert reading["rows"] == [
        {"lower": 0.0, "upper": 2.0, "count": 1},
        {"lower": 2.0, "upper": 4.0, "count": 2},
    ]
    assert reading["excluded_rows"] == 1
    assert constant["rows"] == [{"lower": 7.0, "upper": 7.0, "count": 4}]
    with pytest.raises(ValueError, match="must be numeric"):
        histogram_dataset(tmp_path, dataset_id, columns=["kind"])


def test_calendar_shares_and_threshold_count(dataset, tmp_path):
    _, dataset_id = dataset
    count_if = {"name": "above", "operation": "count_if", "column": "value",
                "condition": {"operator": "gt", "value": 5}}
    result = aggregate_dataset(
        tmp_path, dataset_id, group_by=["date"],
        time_bucket={"column": "date", "interval": "day_type", "format": "%d/%m/%Y"},
        sort_by="date",
        metrics=[{"name": "trip_count", "operation": "count"},
                 {"name": "share", "operation": "row_share"}, count_if],
    )
    assert result["rows"] == [
        {"date": "Weekday", "trip_count": 3, "share": 3 / 7, "above": 0},
        {"date": "Weekend", "trip_count": 3, "share": 3 / 7, "above": 2},
        {"date": None, "trip_count": 1, "share": 1 / 7, "above": 1},
    ]
    result = aggregate_dataset(tmp_path, dataset_id, group_by=[], metrics=[count_if])
    assert result["rows"] == [{"above": 3}]
    not_equal = {**count_if, "condition": {"operator": "ne", "value": 5}}
    result = aggregate_dataset(tmp_path, dataset_id, group_by=[], metrics=[not_equal])
    assert result["rows"] == [{"above": 5}]


def test_independent_steps_survive_a_failed_call_and_reuse_results(dataset, tmp_path):
    from src.data_mining.reasoning_loop import MiningRun

    source, _ = dataset
    run = MiningRun(source, tmp_path / "artifacts", "Count and rank groups")
    loaded = run.profile_source()
    args = {"dataset_id": loaded["outputs"]["load"]["dataset_id"], "group_by": ["group"],
            "metrics": [{"name": "trips", "operation": "count"}], "sort_by": "group"}
    state = run.run_steps([
        {"id": "invalid", "tool": "aggregate_dataset", "arguments": {**args, "sort_by": "typo"}},
        {"id": "valid", "tool": "aggregate_dataset", "arguments": args},
        {"id": "valid", "tool": "aggregate_dataset", "arguments": args},
        {"id": "repeated", "tool": "aggregate_dataset", "arguments": args},
    ])
    assert state["failure"]["step"] == "invalid"
    valid = state["outputs"]["valid"]
    assert [row["group"] for row in valid["rows"]] == ["A", "B", None]
    assert state["outputs"]["repeated"] == {**valid, "reused": True}
    assert sum(operation["tool"] == "aggregate_dataset" for operation in run.operations) == 1
