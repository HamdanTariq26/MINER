"""Plan and resolve dashboard views from structured mining results."""

from math import isfinite
import re


CHART_TYPES = ("bar", "line", "scatter", "pie", "table")
DASHBOARD_PROMPT = """
You plan interactive dashboard views from a presentation brief and structured
mining results. Return one JSON object with title, primary_view, and views.
Each view has a unique id, title, type (bar, line, scatter, pie, table),
source, and fields. Use only data and field names present in the input.
The source has exactly one of:
- rows: a JSON Pointer to a nonempty array of row objects
- records: a list of JSON Pointers to row objects (one per chart row)
- entries: a JSON Pointer to an object with scalar values, exposed as key/value rows
Pointers start at the results object. Escape slash as ~1 and tilde as ~0.
For bar, line, and scatter, fields is [x, y1, ...] with numeric y fields;
scatter also requires numeric x. For pie use [category, value] with unique
categories and nonnegative numeric values forming a whole. For table list
the fields to show. Use dot-separated paths or JSON Pointers for nested fields.
Keep distinct partitions and populations labeled. Choose charts appropriate
to the values and their ordering. Never invent, calculate, or copy values
into the specification. Use only views supported by the available results.
If no requested view can be built, return an empty views list and null
primary_view. Do not return code or interpretation.
""".strip()


def _legacy_operations(result):
    """Recover the selected output saved by runs before operations existed."""
    output = result.get("final_result")
    if not isinstance(output, dict):
        return []
    selected = result.get("selected_attempt_id")
    attempt = next((
        entry for entry in result.get("attempt_history", [])
        if entry.get("attempt_id") == selected and "error" not in entry
    ), {})
    evaluation = (result.get("report") or {}).get("evaluation", {})
    return [{
        "attempt_id": selected,
        "tool": attempt.get("tool", evaluation.get("task")),
        "arguments": attempt.get("arguments", {}),
        "output": output,
        "evaluation": evaluation,
    }]


def presentation_results(result):
    """Expose successful operations and usable held-out results to the planner."""
    operations = result.get("operations")
    if operations is None:
        operations = _legacy_operations(result)
    test = result.get("test_evaluation")
    return {
        "operations": [
            operation for operation in operations
            if "output" in operation and "error" not in operation
        ],
        "selected_attempt_id": result.get("selected_attempt_id"),
        "test_evaluation": test if test and test.get("status") == "ok" else None,
    }


def _lookup(document, pointer):
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError("Source references must be JSON Pointers.")
    item = document
    for segment in pointer[1:].split("/"):
        token = segment.replace("~1", "/").replace("~0", "~")
        if isinstance(item, dict) and token in item:
            item = item[token]
        elif isinstance(item, list) and re.fullmatch(r"0|[1-9][0-9]{0,8}", token) and int(token) < len(item):
            item = item[int(token)]
        else:
            raise ValueError(f"Unresolved data reference {pointer!r}.")
    return item


def _rows(document, source):
    if not isinstance(source, dict) or len(source) != 1:
        raise ValueError("A view needs exactly one data source.")
    kind, reference = next(iter(source.items()))
    if kind == "records" and isinstance(reference, list):
        rows = [_lookup(document, pointer) for pointer in reference]
    elif kind == "rows":
        rows = _lookup(document, reference)
    elif kind == "entries":
        entries = _lookup(document, reference)
        if not isinstance(entries, dict):
            raise ValueError("An entries source must reference an object.")
        rows = [{"key": key, "value": value} for key, value in entries.items()]
    else:
        raise ValueError("Source must use rows, records, or entries.")
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Source must resolve to nonempty object rows.")
    return rows


def _field(row, path):
    if path.startswith("/"):
        row = _lookup(row, path)
    elif path in row:
        row = row[path]
    else:
        for segment in path.split("."):
            if not isinstance(row, dict) or segment not in row:
                raise ValueError(f"Missing field {path!r}.")
            row = row[segment]
    if row is not None and type(row) not in (str, int, float, bool):
        raise ValueError(f"Field {path!r} must contain scalar values.")
    return row


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _view(document, view):
    kind = view.get("type")
    fields = view.get("fields")
    if kind not in CHART_TYPES:
        raise ValueError("Unsupported chart type.")
    if not isinstance(fields, list) or not fields or any(
        not isinstance(field, str) or not field.strip() for field in fields
    ) or len(set(fields)) != len(fields):
        raise ValueError("Fields must be distinct, nonempty strings.")
    rows = [[_field(row, field) for field in fields] for row in _rows(document, view.get("source"))]
    if kind != "table":
        if len(fields) < 2:
            raise ValueError("A chart requires at least two fields.")
        first_numeric = 0 if kind == "scatter" else 1
        if any(not _number(value) for row in rows for value in row[first_numeric:]):
            raise ValueError("Chart measures must contain finite numbers.")
    if kind == "pie":
        labels = [str(row[0]) for row in rows]
        if (len(fields) != 2 or len(set(labels)) != len(labels)
                or any(row[1] < 0 for row in rows) or not any(row[1] > 0 for row in rows)):
            raise ValueError("Pie charts need distinct categories and a positive total.")
    return {"id": view["id"], "title": view["title"], "type": kind, "fields": fields, "rows": rows}


def resolve_dashboard(spec, results):
    """Resolve valid views independently; report unusable views for the caller."""
    if not isinstance(spec, dict) or not isinstance(spec.get("title"), str) or not isinstance(spec.get("views"), list):
        raise ValueError("Expected a dashboard object with title and views.")
    views, errors, ids = [], [], set()
    for index, view in enumerate(spec["views"]):
        view_id = view.get("id") if isinstance(view, dict) else None
        try:
            if not isinstance(view_id, str) or not view_id.strip() or view_id in ids:
                raise ValueError("Each view needs a unique string ID.")
            ids.add(view_id)
            if not isinstance(view.get("title"), str) or not view["title"].strip():
                raise ValueError("Each view needs a title.")
            views.append(_view(results, view))
        except ValueError as exc:
            errors.append({"index": index, "id": view_id, "error": str(exc)})
    primary = spec.get("primary_view")
    if not any(view["id"] == primary for view in views):
        primary = views[0]["id"] if views else None
    return {"title": spec["title"], "primary_view": primary, "views": views, "errors": errors}


def plan_dashboard(decide, *, brief, result):
    """Pass a presentation brief and successful results to a model callback."""
    results = presentation_results(result)
    spec = decide(DASHBOARD_PROMPT, {"brief": brief, "results": results})
    return resolve_dashboard(spec, results)
