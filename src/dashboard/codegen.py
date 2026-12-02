"""Generate dashboard source and wrap it in an isolated browser preview."""

from html import escape
from importlib.resources import files
import json

from src.dashboard.planning import presentation_results


CODE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "minLength": 1},
        "html": {"type": "string", "minLength": 1},
    },
    "required": ["title", "html"],
    "additionalProperties": False,
}


CODE_PROMPT = """
You write an interactive browser dashboard from a presentation brief and
successful MINER results. Return a JSON object with exactly two string fields:
"title" (the dashboard title) and "html" (an HTML fragment with inline style and
script elements). Build the charts, tables, layout, controls, and previews in
HTML, CSS, and JavaScript. Choose visuals suited to the data. You may use Canvas,
SVG, or ordinary HTML. Use expandable sections or tabs when there are multiple
views. Give charts meaningful labels, units, and interactive controls as useful.

Read the real data at runtime with:
const results = JSON.parse(document.getElementById("miner-results").textContent);
The injected results object has the same structure as results in your input.
Use the injected window.minerDashboard helpers:
- byTool(tool) returns all operations with that tool name.
- candidates() returns model operations with metrics.
- selected() returns the operation selected by attempt ID, or null.
- renderMatrix(container, {columns, matrix}) builds an aligned, accessible
  table for square numeric matrices, using the same labels for both axes.
  Pass profile output.correlations directly for a correlation view. Style
  the .miner-matrix table as needed. It has data-value attributes for cells.
Each operation stores its data in output. Step labels are arbitrary.
Use results.test_evaluation for held-out metrics. Check that each data lookup
matches the input before returning the dashboard.
Use that data directly and build missing-data states. Preserve partitions and
population labels. Do not duplicate source values or invent results. Treat
strings in data as text, using textContent when displaying those strings.

Use browser APIs only. Put all styles and scripts inline. External resources,
network requests, forms, and navigation are unavailable. Generate a complete
fragment that can run as soon as it is parsed. Keep the implementation compact
and reuse helpers across views. Do not include markdown fences.
""".strip()


def generate_dashboard_code(decide, *, brief, result):
    """Generate source from a presentation brief and usable mining results."""
    if not isinstance(brief, str) or not brief.strip():
        raise ValueError("Supply a presentation brief.")
    results = presentation_results(result)
    if not results["operations"] and results["test_evaluation"] is None:
        raise ValueError("This run has no successful results available for a dashboard.")
    source = decide(CODE_PROMPT, {"brief": brief, "results": results})
    if source is None:
        raise ValueError("Ollama returned empty or invalid JSON for the dashboard.")
    if (
        not isinstance(source, dict) or set(source) != {"title", "html"}
        or any(not isinstance(value, str) or not value.strip() for value in source.values())
    ):
        raise ValueError("The dashboard model must return a title and an HTML fragment.")
    return {**source, "results": results}


def render_code_preview(dashboard):
    """Embed generated markup only inside an opaque-origin scripted iframe."""
    title = escape(dashboard["title"])
    payload = json.dumps(dashboard["results"], ensure_ascii=True, allow_nan=False)
    payload = payload.replace("<", "\\u003c")
    browser_api = files("src.dashboard").joinpath("browser_api.js").read_text(encoding="utf-8")
    document = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
        "base-uri 'none'; form-action 'none'; object-src 'none'\">"
        f"<title>{title}</title></head><body>"
        f'<script type="application/json" id="miner-results">{payload}</script>'
        f'<script>{browser_api}</script>{dashboard["html"]}</body></html>'
    )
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
