"""Generate dashboard source and wrap it in an isolated browser preview."""

from collections import Counter
from html import escape
from html.parser import HTMLParser
from importlib.resources import files
import json
import re

from src.dashboard.planning import CHART_TYPES, presentation_results, resolve_dashboard


CODE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "minLength": 1},
        "html": {"type": "string", "minLength": 1},
    },
    "required": ["title", "html"],
    "additionalProperties": False,
}


CHART_PLAN_SCHEMA = {
    **CODE_SCHEMA,
    "required": ["title", "charts"],
    "properties": {
        "title": CODE_SCHEMA["properties"]["title"],
        "charts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "kind": {"enum": [kind for kind in CHART_TYPES if kind != "table"]},
                    "fields": {"type": "array", "items": {"type": "string"}, "minItems": 2},
                    "x_label": {"type": "string"},
                    "y_label": {"type": "string"},
                },
                "required": ["source", "kind", "fields", "x_label", "y_label"],
                "additionalProperties": False,
            },
        },
    },
}

CHART_PLAN_PROMPT = """
Choose charts for the presentation brief. Return only title and charts. For each
chart provide source, kind, fields, x_label, y_label. Use a measured
source_id from row_sources. Fields must be from that source.
Put the x field first and use numeric_fields as y measures. For a histogram,
use the lower bin boundary and label it as such. Preserve measured labels and
use more than one chart for complementary findings when supported. Use a table
in the later layout rather than a chart if the evidence is not chartable.
""".strip()

CHART_LAYOUT_PROMPT = """
Write the dashboard HTML, CSS, and working interactions for the brief using the
already validated charts. Return only title and html. Return an HTML fragment for
an existing document body. Omit doctype, html, head, body, and global theme
variable declarations. Every element ID must be unique. Put each exact placeholder
from charts once as plain markup between HTML tags, where its canvas belongs.
Never put placeholders in attributes, comments, scripts, or styles. For example
a chart section can contain a heading, its placeholder, and a short explanation.
MINER will substitute the interactive chart. You may instead use the provided
canvas tag without changing its ID. Do not write other canvas tags
or initialize Chart.js yourself. Use CSS variables --canvas, --line, --ink,
--white, --muted, and --accent. Create the layout suited to these results, use
verified measurements only, and explain key findings and limitations. Use
only inline resources. Choose meaningful controls for the question and the available
evidence. For multiple analytical questions, provide labeled buttons to switch
between relevant views. For a single question, offer a useful way to inspect
the underlying measurements, such as an expandable detail table. Implement
each control with native HTML or inline event listeners and make the first
view visible on load. Use the brief to choose section names and visual hierarchy.
MINER renders measured extrema alongside each bound chart. Use chart evidence to discuss
implications without hardcoding numeric findings in the HTML. Preserve numeric category
codes unless results establish their meanings. Title each chart according to its actual
encoding. Omit unsupported claims about missing columns. Chart controls may listen for the
miner:charts-ready event and call Chart.getChart with a chart id.
""".strip()

CODE_PROMPT = """
You write an interactive browser dashboard from a presentation brief and
successful MINER results. Return a JSON object with the requested fields.
The "title" is the dashboard title and "html" is an HTML fragment with inline style and
script elements. Build the charts, tables, layout, controls, and previews in
HTML, CSS, and JavaScript. Invent the layout for this brief and dataset. Use the
chat theme variables --canvas, --white, --ink, --muted, --line, and --accent
as your base palette. Use minerDashboard.theme.series for chart series colors.
Use those colors for SVG series as well, and use the CSS variables for text and surfaces.
Use readable labels and units, annotate useful comparisons, and make important
views interactive with tooltips, filters, selectors, or accessible detail tables.
For broad analysis, organize the major completed findings into complementary
views. Keep temporal axes in chronological order and rank categories only when
doing so answers the question. When reporting a maximum or minimum, check for ties
in the measured values and report them rather than selecting the first match.
Explain each view's evidence or limits. Include a
summary, model comparisons or baseline metrics when measured, and limitations
when useful. A focused request may need only one view. Do not add sections for
tools or analyses that were not performed.

Chart.js 4 is bundled and already available as the global Chart. For standalone code without chart declarations, use new Chart
with an actual canvas, a responsive parent with a defined height, and
maintainAspectRatio: false. SVG and browser APIs are also available. Use regular
category labels for temporal charts unless you implement your own parsing. Do
not load a script, font, adapter, stylesheet, or library from the network.

Read the real data at runtime with:
const results = JSON.parse(document.getElementById("miner-results").textContent);
The injected results object has the same structure as results in your input.
Use the injected window.minerDashboard helpers:
- byTool(tool) returns all operations with that tool name.
- candidates() returns model operations with metrics.
- selected() returns the operation selected by attempt ID, or null.
- rows(operationIndex, outputPath, fieldNames) reads measured row objects from
  the full result. Take all three arguments from the supplied row_sources.
Use row_sources for exact operation indices, paths, fields, and full row counts.
Each operation stores its data in output. Step labels are arbitrary.
Use results.test_evaluation for held-out metrics. Check that each data lookup
matches the input before returning the dashboard. Preserve encoded category values
unless a verified label mapping is supplied in the input.
Use that data directly and build missing-data states. Preserve partitions and
population labels. Do not duplicate source values or invent results. Treat
strings in data as text, using textContent when displaying those strings.

Use browser APIs only. Put all styles and scripts inline. External resources,
network requests, forms, and navigation are unavailable. Generate a complete
fragment that can run as soon as it is parsed. Keep the implementation compact
and reuse helpers across views. Do not include markdown fences.
""".strip()


class DashboardFragment(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = Counter()
        self.canvases = []

    def handle_decl(self, decl):
        raise ValueError("Return an HTML fragment without a document declaration.")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def validate(self, html):
        self.feed(html)
        self.close()
        if duplicates := [key for key, count in self.ids.items() if count > 1]:
            raise ValueError(f"Dashboard element IDs must be unique. Duplicates: {', '.join(duplicates)}.")
        if reserved := self.ids.keys() & {"miner-results", "miner-chart-data", "miner-preview"}:
            raise ValueError(f"Dashboard element IDs conflict with the preview: {', '.join(sorted(reserved))}.")
        if re.search(r"--(?:canvas|white|ink|muted|line|accent)\s*:", html, re.IGNORECASE):
            raise ValueError("Use the supplied theme variables without redefining them.")

    def handle_starttag(self, tag, attrs):
        if tag in {"html", "head", "body", "title"}:
            raise ValueError(f"Return an HTML fragment without a <{tag}> wrapper.")
        identifier = dict(attrs).get("id")
        if identifier:
            self.ids[identifier] += 1
        if tag == "canvas":
            self.canvases.append(identifier)
        if tag == "meta":
            metadata = dict(attrs)
            if set(metadata) == {"charset"} or (
                set(metadata) == {"name", "content"} and metadata["name"] == "viewport"
            ):
                return
            raise ValueError("The dashboard can only declare charset or viewport metadata.")
        if tag in {"iframe", "object", "embed", "frame", "base", "link"}:
            raise ValueError(f"The dashboard fragment uses an unsupported <{tag}> element.")
        for name, value in attrs:
            if name in {"src", "href", "srcset", "action", "formaction"} and value:
                if tag == "script" or not value.startswith(("#", "data:image/")):
                    raise ValueError("Dashboard resources must be inline. Chart.js is already available.")

def row_sources(results):
    """Describe real row paths and fields without repeating any data values."""
    def scan(value, path):
        if isinstance(value, dict):
            for key, entry in value.items():
                yield from scan(entry, [*path, key])
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            fields = [key for key, entry in value[0].items()
                      if entry is None or type(entry) in (str, bool, int, float)]
            if fields:
                numeric_fields = [key for key in fields if any(
                    type(row.get(key)) in (int, float) for row in value[:12] if isinstance(row, dict)
                )]
                yield {"path": path, "count": len(value), "fields": fields, "numeric_fields": numeric_fields}
            if len(path) < 3:
                for index, row in enumerate(value[:8]):
                    for key, entry in row.items():
                        if isinstance(entry, list):
                            yield from scan(entry, [*path, index, key])

    return [
        {"operation": index, "tool": operation.get("tool"), **source}
        for index, operation in enumerate(results["operations"])
        for source in scan(operation["output"], [])
    ]

def bind_charts(declarations, sources, results, title):
    """Resolve each coder-chosen chart against measured rows before saving it."""
    if not isinstance(declarations, list):
        raise ValueError("Return a charts array for the generated canvases.")
    views = []
    specification = CHART_PLAN_SCHEMA["properties"]["charts"]["items"]
    for chart in declarations:
        if not isinstance(chart, dict) or set(chart) != {*specification["required"], "canvas_id"}:
            raise ValueError("Each chart must declare its canvas, source, type, fields, and axis labels.")
        canvas = chart["canvas_id"]
        source_id = chart["source"]
        source = sources.get(source_id) if isinstance(source_id, str) else None
        if source is None:
            raise ValueError(f"Chart {canvas!r} must use a source_id from row_sources: {source_id!r}.")
        if (chart["kind"] not in specification["properties"]["kind"]["enum"]
                or not all(isinstance(chart[key], str) for key in ("x_label", "y_label"))):
            raise ValueError(f"Chart {canvas!r} has an unsupported chart type or invalid axis labels.")
        fields = chart["fields"]
        if not isinstance(fields, list) or len(fields) < 2 or any(field not in source["fields"] for field in fields):
            raise ValueError(f"Chart {canvas!r} must use fields from {source_id}: {source['fields']}.")
        path = ["operations", source["operation"], "output", *source["path"]]
        pointer = "/" + "/".join(str(part).replace("~", "~0").replace("/", "~1") for part in path)
        views.append({
            "id": canvas, "title": canvas, "type": chart["kind"],
            "source": {"rows": pointer},
            "fields": ["/" + field.replace("~", "~0").replace("/", "~1") for field in fields],
        })
    resolved = resolve_dashboard({"title": title, "views": views}, results)
    if resolved["errors"]:
        raise ValueError("Invalid chart bindings: " + "; ".join(
            f"{issue['id']}: {issue['error']}" for issue in resolved["errors"]
        ))
    bound = []
    for view, chart in zip(resolved["views"], declarations):
        source = sources[chart["source"]]
        output = results["operations"][source["operation"]]["output"]
        field = chart["fields"][0]
        bucket = output.get("time_bucket") or {}
        if source["tool"] == "histogram_dataset" or bucket.get("column") == field or chronological(field):
            if chart["kind"] != "pie":
                view["rows"] = chronological_rows(view["rows"])
        bound.append({**view, "fields": chart["fields"], "x_label": chart["x_label"],
                      "y_label": chart["y_label"], "source_id": chart["source"]})
    return bound


def chronological(field):
    return bool(re.search(r"(?:^|_)(?:hour|weekday|date|datetime|timestamp|month|year)(?:_|$)",
                          field, re.IGNORECASE))


def chronological_rows(rows):
    return sorted(rows, key=lambda row: (
        row[0] is None, isinstance(row[0], str), row[0] if row[0] is not None else 0
    ))


def chart_evidence(chart):
    """Compute bounds over the entire bound source before any prompt sampling."""
    evidence = []
    for index, field in enumerate(chart["fields"][1:], 1):
        values = [row[index] for row in chart["rows"] if type(row[index]) in (int, float)]
        if not values:
            continue
        entry = {"field": field}
        for label, value in (("min", min(values)), ("max", max(values))):
            groups = [row[0] for row in chart["rows"] if row[index] == value]
            entry[label] = {"value": value, "groups": groups[:3], "group_count": len(groups)}
        evidence.append(entry)
    return evidence


def generate_dashboard_code(decide, *, brief, result):
    """Generate source from a presentation brief and usable mining results."""
    if not isinstance(brief, str) or not brief.strip():
        raise ValueError("Supply a presentation brief.")
    results = presentation_results(result)
    if not results["operations"] and results["test_evaluation"] is None:
        raise ValueError("This run has no successful results available for a dashboard.")
    available = {f"source_{index}": entry for index, entry in enumerate(row_sources(results), start=1)}
    source = decide(CODE_PROMPT, {
        "brief": brief,
        "row_sources": [{"source_id": key, **entry} for key, entry in available.items()],
        "results": results,
    })
    if source is None:
        raise ValueError("Ollama returned empty or invalid JSON for the dashboard.")
    required = {"title", "html"}
    if (
        not isinstance(source, dict) or set(source) != required
        or any(not isinstance(value, str) or not value.strip() for value in (source["title"], source["html"]))
    ):
        raise ValueError(f"The dashboard model must return these fields: {sorted(required)}.")
    fragment = DashboardFragment()
    fragment.validate(source["html"])
    return {**source, "results": results}


def generate_dashboard_with_layout(decide, *, brief, result, on_layout_retry=None):
    """Get validated chart bindings first, then give the coder exact layout placeholders."""
    results = presentation_results(result)
    if not results["operations"]:
        raise ValueError("This run has no successful results available for a dashboard.")
    available = {f"source_{n}": source for n, source in enumerate(row_sources(results), 1)}
    state = {
        "brief": brief, "results": results,
        "row_sources": [{"source_id": key, **source} for key, source in available.items()],
    }
    plan = decide(CHART_PLAN_PROMPT, state, CHART_PLAN_SCHEMA)
    if (not isinstance(plan, dict) or not isinstance(plan.get("title"), str)
            or not plan["title"].strip() or not isinstance(plan.get("charts"), list)):
        raise ValueError("The dashboard model must return a title and a chart plan.")
    charts = []
    for index, chart in enumerate(plan["charts"], 1):
        if not isinstance(chart, dict):
            raise ValueError("Each planned chart must be an object.")
        identifier = f"miner-chart-{index}"
        charts.append({**chart, "canvas_id": identifier})

    validated = bind_charts(charts, available, results, plan["title"])
    state["charts"] = [
        {"id": chart["id"], "placeholder": f"{{{{{chart['id']}}}}}", "kind": chart["type"],
         "fields": chart["fields"], "x_label": chart["x_label"], "y_label": chart["y_label"],
         "row_count": len(chart["rows"]), "source_id": chart["source_id"],
         "evidence": chart_evidence(chart), "canvas": f'<canvas id="{chart["id"]}"></canvas>'}
        for chart in validated
    ]

    def lay_out(layout_state):
        source = decide(CHART_LAYOUT_PROMPT, layout_state, CODE_SCHEMA)
        if (not isinstance(source, dict) or not all(isinstance(source.get(key), str) and source[key].strip()
                                                   for key in ("title", "html"))):
            raise ValueError("Return a dashboard title and an HTML fragment.")
        html = source["html"]
        for chart in state["charts"]:
            slot = chart["placeholder"]
            if html.count(slot) > 1:
                raise ValueError(f"Place the exact placeholder {slot} once in the dashboard HTML.")
            html = html.replace(slot, f'<canvas id="{chart["id"]}"></canvas>')
        structure = DashboardFragment()
        structure.validate(html)
        if (Counter(structure.canvases) != Counter(chart["id"] for chart in validated)
                or any(structure.ids[chart["id"]] != 1 for chart in validated)):
            raise ValueError("Place each supplied placeholder or canvas in visible HTML, using every ID exactly once.")
        if re.search(r"\bnew\s+(?:window\.)?Chart\s*\(", html):
            raise ValueError("Use the chart placeholders and leave chart initialization to MINER.")
        return {"title": source["title"], "html": html, "charts": validated, "results": results}

    try:
        return lay_out(state)
    except ValueError as exc:
        if on_layout_retry:
            on_layout_retry()
        try:
            return lay_out({**state, "brief": f"{brief}\nCorrect the layout error: {exc}"})
        except ValueError:
            if not validated:
                raise
            return {"title": plan["title"], "html": measured_layout(plan["title"], validated),
                    "charts": validated, "results": results}


def measured_layout(title, charts):
    """Keep bound charts usable when the generated layout fails validation."""
    tabs, panels = [], []
    for index, chart in enumerate(charts):
        canvas = escape(chart["id"], quote=True)
        label = escape(f'{chart["y_label"] or ", ".join(chart["fields"][1:])} by '
                       f'{chart["x_label"] or chart["fields"][0]}')
        hidden = " hidden" if index else ""
        tabs.append(f'<button type="button" data-miner-view="panel-{canvas}" '
                    f'aria-controls="panel-{canvas}" aria-pressed="{str(not index).lower()}">{label}</button>')
        panels.append(f'<section id="panel-{canvas}" data-miner-panel{hidden}>'
                      f'<h2>{label}</h2><canvas id="{canvas}"></canvas></section>')
    return f"<h1>{escape(title)}</h1><nav>{''.join(tabs)}</nav>{''.join(panels)}"


def render_code_preview(dashboard, *, theme="", hosted=False):
    """Embed generated markup only inside an opaque-origin scripted iframe."""
    title = escape(dashboard["title"])
    payload = json.dumps(dashboard["results"], ensure_ascii=True, allow_nan=False)
    payload = payload.replace("<", "\\u003c")
    bound_charts = [
        {**chart, "rows": chronological_rows(chart["rows"])}
        if chart["type"] != "pie" and chronological(chart["fields"][0]) else chart
        for chart in dashboard.get("charts", [])
    ]
    html = dashboard["html"]
    if hosted:
        try:
            DashboardFragment().validate(html)
        except ValueError:
            html = measured_layout(dashboard["title"], bound_charts) if bound_charts else (
                "<p role='alert'>The saved dashboard layout could not be displayed.</p>"
            )
    chart_data = json.dumps(
        [{**chart, "evidence": chart_evidence(chart)} for chart in bound_charts],
        ensure_ascii=True, allow_nan=False,
    )
    chart_data = chart_data.replace("<", r"\u003c")
    assets = files("src.dashboard")
    charts = assets.joinpath("vendor", "chart.umd.min.js").read_text(encoding="utf-8")
    browser_api = assets.joinpath("browser_api.js").read_text(encoding="utf-8")
    document = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
        "base-uri 'none'; form-action 'none'; object-src 'none'\">"
        f"<title>{title}</title><style>{theme}"
        "html{overflow-x:hidden}body{margin:0}#miner-preview{display:flow-root;padding:1rem}"
        ".miner-chart-frame{position:relative;width:100%;height:clamp(280px,48vw,440px)}"
        ".miner-chart-evidence{color:var(--muted);font-size:.9rem}"
        "[data-miner-panel][hidden]{display:none!important}"
        "nav button[data-miner-view]{margin:0 .4rem .4rem 0;padding:.5rem;"
        "background:var(--white);color:var(--ink);border:1px solid var(--line);border-radius:.4rem}"
        "nav button[aria-pressed=true]{border-color:var(--accent)}"
        "</style></head><body>"
        f'<script type="application/json" id="miner-results">{payload}</script>'
        f'<script type="application/json" id="miner-chart-data">{chart_data}</script>'
        f'<script>{charts}</script><script>{browser_api}</script><main id="miner-preview">{html}</main>'
        f'<script>window.minerDashboard.mountCharts({str(hosted).lower()});</script></body></html>'
    )
    if hosted:
        return document
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
        "frame-src 'none'; base-uri 'none'; form-action 'none'\">"
        f"<title>{title}</title>"
        '<style>html,body,iframe{width:100%;height:100%;margin:0;border:0}'
        'iframe{display:block}</style></head><body>'
        f'<iframe sandbox="allow-scripts" referrerpolicy="no-referrer" title="{title}" '
        f'srcdoc="{escape(document, quote=True)}"></iframe></body></html>'
    )
