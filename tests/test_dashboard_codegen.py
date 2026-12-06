import io
import json
from html.parser import HTMLParser

import pytest

import run_dashboard_cli
from src.data_mining import ollama_adapter


def test_cli_runs_generated_code_only_in_sandbox(tmp_path, monkeypatch):
    result = tmp_path / "result.json"
    result.write_text(json.dumps({
        "operations": [{"output": {"label": "</script>"}}, {"error": "failed"}],
    }), encoding="utf-8")
    source = "<script>document.body.dataset.generated = 'yes';</script>"

    def provider(model, *, max_output_tokens, timeout, json_schema):
        assert model == "qwen3.8:27b"
        assert max_output_tokens == 8192
        assert timeout == 900
        assert json_schema["required"] == ["title", "html"]

        def decide(prompt, state):
            assert state["brief"] == "Show the results"
            assert len(state["results"]["operations"]) == 1
            assert "miner-results" in prompt
            return {"title": 'Generated "<preview>"', "html": source}

        return decide

    monkeypatch.setattr(run_dashboard_cli, "ollama_decider", provider)
    monkeypatch.setattr("sys.argv", [
        "run_dashboard_cli.py", str(result), "--brief", "Show the results",
        "--model", "qwen3.8:27b", "--max-output-tokens", "8192",
    ])
    run_dashboard_cli.main()
    page = result.with_name("dashboard.html").read_text(encoding="utf-8")

    class Preview(HTMLParser):
        frames = []
        outer_scripts = []

        def handle_starttag(self, tag, attrs):
            if tag == "iframe":
                self.frames.append(dict(attrs))
            if tag == "script":
                self.outer_scripts.append(attrs)

    parser = Preview()
    parser.feed(page)
    frame, = parser.frames
    assert not parser.outer_scripts
    assert frame["sandbox"] == "allow-scripts"
    assert "default-src 'none'" in frame["srcdoc"]
    assert source in frame["srcdoc"]
    assert "\\u003c/script>" in frame["srcdoc"]


def test_dashboard_reports_truncated_ollama_response(monkeypatch):
    def respond(request, timeout):
        payload = json.loads(request.data)
        assert payload["format"] == run_dashboard_cli.CODE_SCHEMA
        assert payload["options"]["num_predict"] == 8192
        return io.BytesIO(json.dumps({
            "done_reason": "length", "message": {"content": '{"title":"Partial"'},
        }).encode())

    monkeypatch.setattr(ollama_adapter, "urlopen", respond)
    decide = ollama_adapter.ollama_decider(
        "qwen3.8:27b", json_schema=run_dashboard_cli.CODE_SCHEMA, max_output_tokens=8192,
    )
    with pytest.raises(ValueError, match="truncated.*8192-token"):
        decide("Generate dashboard", {})


def test_dashboard_binds_nested_measured_rows_before_rendering():
    from src.dashboard.codegen import generate_dashboard_with_layout

    result = {"operations": [{"tool": "histogram_dataset", "output": {
        "distributions": [{"column": "measurement", "rows": [
            {"lower": 0, "upper": 2, "count": 3}, {"lower": 2, "upper": 4, "count": 5},
        ]}],
    }}]}

    def build(fields):
        def decide(prompt, state, schema):
            if "charts" in state:
                return {"title": "Measured distribution",
                        "html": '<meta name="viewport" content="width=device-width">'
                                + state["charts"][0]["placeholder"]}
            assert state["row_sources"][-1]["path"] == ["distributions", 0, "rows"]
            return {
                "title": "Measured distribution",
                "charts": [{
                    "source": state["row_sources"][-1]["source_id"],
                    "kind": "bar", "fields": fields, "x_label": "Bin lower bound", "y_label": "Count",
                }],
            }
        return generate_dashboard_with_layout(decide, brief="Show the distribution", result=result)

    dashboard = build(["lower", "count"])
    assert dashboard["charts"][0]["rows"] == [[0, 3], [2, 5]]
    with pytest.raises(ValueError, match="must use fields"):
        build(["lower", "missing_count"])


def test_invalid_full_document_and_duplicate_tabs_fall_back_to_measured_views():
    from src.dashboard.codegen import generate_dashboard_with_layout, render_code_preview

    source = {"operations": [{"tool": "aggregate_dataset", "output": {
        "rows": [{"pickup_hour": 4, "count": 2}, {"pickup_hour": 18, "count": 9},
                 {"pickup_hour": 6, "count": 3}, {"pickup_hour": 19, "count": 9}],
    }}]}
    layout_calls = []

    def decide(prompt, state, schema):
        if "charts" not in state:
            declaration = {"source": "source_1", "kind": "bar", "fields": ["pickup_hour", "count"],
                           "x_label": "Hour", "y_label": "Trips"}
            return {"title": "Trip volume", "charts": [declaration, declaration]}
        layout_calls.append(state["brief"])
        assert state["charts"][0]["evidence"][0]["max"] == {
            "value": 9, "groups": [18, 19], "group_count": 2,
        }
        slots = "".join(chart["placeholder"] for chart in state["charts"])
        if len(layout_calls) == 1:
            return {"title": "Trip volume", "html": "<!doctype html><html>" + slots + "</html>"}
        return {"title": "Trip volume", "html": '<button id="view1"></button><section id="view1">'
                + slots + "</section>"}

    dashboard = generate_dashboard_with_layout(decide, brief="Test", result=source)
    assert dashboard["charts"][0]["rows"] == [[4, 2], [6, 3], [18, 9], [19, 9]]
    assert len(layout_calls) == 2 and "document declaration" in layout_calls[1]
    assert 'data-miner-view="panel-miner-chart-2"' in dashboard["html"]
    page = render_code_preview(dashboard, hosted=True)
    assert "<iframe" not in page
    assert page.count("<!doctype html>") == 1
