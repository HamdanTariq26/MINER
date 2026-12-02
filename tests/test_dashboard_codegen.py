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
