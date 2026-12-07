import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.request import Request, urlopen

import pytest

from run_miner_web import Handler
from src.data_mining.chat_settings import ChatSettings


@contextmanager
def serve(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server, f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


@pytest.mark.parametrize("scenario", ["sum", "count"])
def test_chat_routes_streams_and_reuses_results(tmp_path, scenario):
    calls = []
    if scenario == "count":
        source = b"department,issue_type\nOperations,Login\nOperations,Printer\nSupport,Login\n"
        group = "department"
        metric = {"name": "total", "operation": "count"}
        expected_row = {"department": "Operations", "total": 2}
        goal = "Count incidents by department"
        chunks = ["Operations ", "had 2 incidents."]
    else:
        source = b"group,value\nA,5\nA,7\nB,4\n"
        group = "group"
        metric = {"name": "total", "operation": "sum", "column": "value"}
        expected_row = {"group": "A", "total": 12}
        goal = "Sum value by group"
        chunks = ["Group A ", "totals 12."]
    brief = f"Show results by {group}"

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((payload, self.headers.get("Authorization")))
            messages = payload["messages"]
            model = payload["model"]
            if payload["stream"]:
                body = "".join(
                    "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\n"
                    for text in chunks
                ) + "data: [DONE]\n\n"
            else:
                if model == "main":
                    action = "dashboard" if messages[-1]["content"] == "Show that again" else "mining_only"
                    decision = {"action": action, "mining_goal": goal,
                                "dashboard_brief": "Repeat grouped totals" if action == "dashboard" else brief}
                else:
                    state = json.loads(messages[-1]["content"])
                    if model == "dashboard":
                        fail = scenario == "count" and state["brief"].startswith("Repeat grouped totals")
                        if fail:
                            decision = {"title": "Invalid", "html": '<script src="https://example.org/chart.js"></script>'}
                        else:
                            aggregate = next(source for source in state["row_sources"]
                                             if source["tool"] == "aggregate_dataset" and source["path"] == ["rows"])
                            if "charts" in state:
                                chart = state["charts"][0]
                                slot = chart["canvas"] if scenario == "count" else chart["placeholder"]
                                decision = {"title": "Group totals", "html": f"<h1>Group totals</h1>{slot}"}
                            else:
                                decision = {
                                    "title": "Group totals",
                                    "charts": [{
                                        "source": aggregate["source_id"], "kind": "bar",
                                        "fields": [group, "total"], "x_label": group, "y_label": "Total",
                                    }],
                                }
                    else:
                        outputs = state["latest"]["outputs"]
                        if "load" in outputs:
                            decision = {"action": "run_tools", "steps": [{
                                "id": "totals", "tool": "aggregate_dataset", "arguments": {
                                    "dataset_id": outputs["load"]["dataset_id"],
                                    "group_by": [group],
                                    "metrics": [metric],
                                },
                            }]}
                        else:
                            decision = {"action": "completed", "goal_status": "met",
                                        "selected_attempt_id": ("unknown-attempt" if scenario == "count"
                                                                else outputs["totals"]["attempt_id"])}
                body = json.dumps({"choices": [{"message": {"content": json.dumps(decision)}}]})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body.encode())

    def fetch(url, data=None, headers=None):
        request_headers = {"X-MINER-Request": "1", **(headers or {})}
        if isinstance(data, dict):
            data = json.dumps(data).encode()
            request_headers["Content-Type"] = "application/json"
        with urlopen(Request(url, data=data, headers=request_headers), timeout=10) as response:
            return response.read().decode()

    with serve(Provider) as (_, provider_url), serve(Handler) as (app, base):
        app.settings = ChatSettings(tmp_path / "settings.json")
        app.runs, app.uploads = tmp_path / "runs", tmp_path / "uploads"
        app.runs.mkdir()
        app.uploads.mkdir()
        config = app.settings.public()
        config["tool_turns"] = 1
        for name, profile in config["roles"].items():
            profile.update(provider="api", model=name)
            config["providers"][name].update(url=provider_url, key=f"mock-{name}-key", json_mode=True)
        public = json.loads(fetch(base + "/api/settings", config))
        assert all(connection["has_key"] for connection in public["providers"].values())
        assert "mock-main-key" not in (tmp_path / "settings.json").read_text(encoding="utf-8")
        assert "mock-main-key" not in json.dumps(public)

        upload = json.loads(fetch(base + "/api/upload", source,
                                  {"X-MINER-Filename": "sample.csv"}))
        messages = [{"role": "user", "content": goal}]
        events = [json.loads(line) for line in fetch(base + "/api/chat", {
            "dataset": upload["id"], "messages": messages,
        }).splitlines()]
        stages = [event["text"] for event in events if event["type"] == "status"]
        partial_stage = ["Saved partial analysis"] if scenario == "count" else []
        assert stages == ["Loading dataset", "Profiling dataset", "Planning analysis", "Running analysis",
                          "Computing grouped statistics", *partial_stage, "Building dashboard", "Writing findings"]
        assert [payload["model"] for payload, _ in calls] == ["main", "mining", "mining", "dashboard", "dashboard", "main"]
        plan = calls[0][0]["messages"][0]["content"]
        assert 'Dataset profile' in plan and json.dumps({"name": group})[1:-1] in plan and '"rows": 3' in plan
        mining_state = json.loads(calls[1][0]["messages"][-1]["content"])
        assert mining_state["goal"] == goal
        assert mining_state["latest"]["outputs"]["profile"]["dataset"]["rows"] == 3
        chart_state = json.loads(calls[3][0]["messages"][-1]["content"])
        assert chart_state["brief"].startswith(brief)
        assert chart_state["results"]["operations"][2]["output"]["rows"][0] == expected_row
        assert [event["text"] for event in events if event["type"] == "text"] == chunks
        assert events[-1]["type"] == "done"

        result_id = next(event["id"] for event in events if event["type"] == "result")
        dashboard_event = next(event for event in events if event["type"] == "dashboard")
        assert dashboard_event["inline"] is True
        dashboard_id = dashboard_event["id"]
        timing = next(event for event in events if event["type"] == "timing")
        assert {"profiling", "planning", "mining", "dashboard", "reply"} <= timing["phases"].keys()
        assert abs(timing["total_seconds"] - sum(timing["phases"].values())) <= 0.005
        assert (app.runs / result_id / "timing.json").is_file()
        report = json.loads(fetch(base + f"/runs/{result_id}/result.json"))
        assert report["final_result"]["rows"][0] == expected_row
        if scenario == "count":
            assert report["goal_status"] == "partially_met"
            assert report["completion_error"] == "Select an existing successful attempt_id."
        with urlopen(base + f"/runs/{dashboard_id}/dashboard.html", timeout=5) as response:
            page = response.read().decode()
            assert response.headers["X-Frame-Options"] == "SAMEORIGIN"
            assert "frame-ancestors 'self'" in response.headers["Content-Security-Policy"]
            assert "Group totals" in page
            assert "miner-chart-data" in page
            assert "Chart.js v4.5.1" in page

        calls.clear()
        messages.extend([{"role": "assistant", "content": "".join(chunks)},
                         {"role": "user", "content": "Show that again"}])
        followup = fetch(base + "/api/chat", {"result": result_id, "messages": messages})
        assert '"type": "done"' in followup
        if scenario == "count":
            assert '"type": "dashboard"' not in followup
            assert "Retrying dashboard generation" in followup
            assert "Dashboard unavailable" in followup
        else:
            assert '"type": "dashboard"' in followup
        expected = ["main", "dashboard", "dashboard", "main"]
        assert [payload["model"] for payload, _ in calls] == expected
        assert all(auth == f"Bearer mock-{payload['model']}-key" for payload, auth in calls)
        assert calls[0][0]["messages"][1:] == messages
        assert calls[-1][0]["messages"][1:] == messages
        calls.clear()
        if scenario == "count":
            # A legacy result lacks the upload ID. A matching filename is insufficient.
            legacy = app.runs / result_id / "result.json"
            saved = json.loads(legacy.read_text(encoding="utf-8"))
            saved.pop("source_upload_id")
            legacy.write_text(json.dumps(saved), encoding="utf-8")
        next_upload = json.loads(fetch(base + "/api/upload", source,
                                       {"X-MINER-Filename": "sample.csv"}))
        switched = fetch(base + "/api/chat", {
            "dataset": next_upload["id"], "result": result_id,
            "messages": [*messages, {"role": "user", "content": goal}],
        })
        assert '"type": "done"' in switched
        assert "Prior analysis available: no" in calls[0][0]["messages"][0]["content"]


def test_migrates_selected_connections_and_saves_them_by_role(tmp_path):
    path = tmp_path / "settings.json"
    original = ChatSettings(path).public()
    original["providers"] = [
        {"url": "https://api.example/v1", "json_mode": False},
        {"url": "https://mining.example/v1", "json_mode": False},
        {"url": "https://dashboard.example/v1", "json_mode": True},
    ]
    original["roles"]["main"].update(provider="2", model="old-main")
    path.write_text(json.dumps(original), encoding="utf-8")

    settings = ChatSettings(path)
    migrated = settings.public()
    assert migrated["roles"]["main"]["provider"] == "api"
    assert migrated["roles"]["main"]["model"] == "old-main"
    assert migrated["providers"]["main"]["url"] == "https://dashboard.example/v1"
    assert migrated["providers"]["mining"]["url"] == "https://mining.example/v1"

    migrated["providers"]["main"]["url"] = "https://main.example/v1"
    settings.save(migrated)
    persisted = ChatSettings(path).public()
    assert persisted["providers"]["main"]["url"] == "https://main.example/v1"
    assert persisted["providers"]["dashboard"]["url"] == "https://dashboard.example/v1"


def test_high_output_ceiling_leaves_room_for_evidence(monkeypatch):
    from types import SimpleNamespace
    from src.data_mining import chat_connection
    from src.data_mining.chat_workflow import dashboard_context, summary

    profile = {"provider": "ollama", "model": "test", "context": 32768, "output": 31000}
    monkeypatch.setattr(chat_connection, "ollama_model_limits", lambda _: {"context": 32768, "output": None})
    connection = chat_connection.ChatConnection(profile, {})
    saved = {}
    monkeypatch.setattr(chat_connection, "build_opener", lambda _: SimpleNamespace(
        open=lambda request, timeout: saved.update(json.loads(request.data)),
    ))
    connection.request([{"role": "user", "content": "x" * 32000}], stream=True)
    assert 10000 < saved["options"]["num_predict"] < 23000
    connection.request([{"role": "user", "content": "choose a tool"}], stream=False,
                       structured=True, schema={"type": "object"})
    assert saved["options"]["num_predict"] == 31000
    connection.request([{"role": "user", "content": "build a layout"}], stream=False,
                       structured=True, schema={"properties": {"html": {"type": "string"}}})
    assert saved["options"]["num_predict"] == 31000

    operations = []
    for index in range(8):
        rows = [{"pickup_hour": hour, "trip_count": hour * (index + 1)} for hour in range(24)]
        operations.append({"tool": "aggregate_dataset", "output": {
            "group_by": ["pickup_hour"], "metrics": [{"name": "trip_count"}], "rows": rows,
        }})
    result = {"operations": operations, "goal_status": "partially_met", "goal": "Taxi analysis",
              "report": {"evaluation": {"task": "aggregation"}}}
    evidence = json.loads(summary(result, 12000))
    assert evidence["goal_status"] == "partially_met"
    assert evidence["evaluation"]["task"] == "aggregation"
    assert len(evidence["measurements"]) == 8
    excerpt = dashboard_context({"results": {**result, "test_evaluation": None}}, connection)
    assert len(excerpt["results"]["operations"][-1]["output"]["rows"]) == 24
    assert json.loads(summary(result, 900))["goal_status"] == "partially_met"


def test_unverified_completion_retries_then_saves_partial(tmp_path):
    from src.data_mining.reasoning_loop import MiningRun, continue_mining

    source = tmp_path / "source.csv"
    source.write_text("group,value\nA,3\nA,4\n", encoding="utf-8")
    run = MiningRun(source, tmp_path / "artifacts", "Count high values")
    initial = run.profile_source()
    selected = initial["outputs"]["profile"]["attempt_id"]
    missing = [{"requirement": "Count high values", "attempt_id": None, "gap": "Missing threshold count."}]
    seen = []

    def decide(prompt, state):
        seen.append(state)
        return {"action": "completed", "selected_attempt_id": selected, "goal_status": "met"}

    result = continue_mining(run, decide, latest=initial, max_tool_turns=1, check_coverage=lambda: missing)
    assert seen[-1]["coverage"] == missing
    assert result["goal_status"] == "partially_met"
    assert result["coverage"] == missing


def test_reply_evidence_preserves_top_groups_from_ascending_results():
    from src.data_mining.chat_workflow import summary

    operation = {"tool": "aggregate_dataset", "arguments": {"sort_by": "trips", "descending": False},
                 "output": {"group_by": ["zone"], "metrics": [{"name": "trips"}],
                            "rows": [{"zone": zone, "trips": zone} for zone in range(30)]}}
    evidence = json.loads(summary({"operations": [operation]}, 4000))
    ranked = evidence["measurements"][0]["highest_ranked_rows"]
    assert [row["zone"] for row in ranked] == list(range(29, 19, -1))


def test_stalled_recovery_audits_before_the_final_turn(tmp_path):
    from src.data_mining.reasoning_loop import MiningRun, continue_mining

    source = tmp_path / "source.csv"
    source.write_text("group,value\nA,3\n", encoding="utf-8")
    run = MiningRun(source, tmp_path / "artifacts", "Count by group")
    initial = run.profile_source()
    dataset = initial["outputs"]["load"]["dataset_id"]
    selected = initial["outputs"]["profile"]["attempt_id"]
    coverage = [{"requirement": "Count by group", "attempt_id": None, "gap": "No grouped count."}]
    states = []
    audits = []

    def check():
        audits.append(len(states))
        return coverage

    def decide(prompt, state):
        states.append(state)
        if len(states) == 1:
            return {"action": "run_tools", "steps": [{
                "id": "counts", "tool": "aggregate_dataset",
                "arguments": {"dataset_id": dataset, "group_by": ["group"], "sort_by": "typo",
                              "metrics": [{"name": "count", "operation": "count"}]},
            }]}
        return {"action": "completed", "selected_attempt_id": selected, "goal_status": "met"}

    result = continue_mining(run, decide, latest=initial, max_tool_turns=2, check_coverage=check)
    assert audits == [1]
    assert states[1]["coverage"] == coverage
    assert result["goal_status"] == "partially_met"


def test_automatic_model_limits_and_manual_overrides(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from src.data_mining import chat_connection

    profile = {"provider": "ollama", "model": "test", "context": None, "output": None}
    monkeypatch.setattr(chat_connection, "ollama_model_limits", lambda _: {"context": 262144, "output": None})
    saved = {}
    monkeypatch.setattr(chat_connection, "build_opener", lambda _: SimpleNamespace(
        open=lambda request, timeout: saved.update(json.loads(request.data)),
    ))
    settings = ChatSettings(tmp_path / "settings.json")
    config = settings.public()
    config["roles"]["main"] = profile
    settings.save(config)
    profile = ChatSettings(settings.path).snapshot()["roles"]["main"]
    connection = chat_connection.ChatConnection(profile, {})
    connection.request([{"role": "user", "content": "hello"}], stream=True)
    assert saved["options"]["num_ctx"] == 262144
    assert 260000 < saved["options"]["num_predict"] < 262144
    connection = chat_connection.ChatConnection({**profile, "context": 65536, "output": 1200}, {})
    connection.request([{"role": "user", "content": "hello"}], stream=True)
    assert saved["options"] == {"num_ctx": 65536, "num_predict": 1200}
