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

import io
import json
import sys

import pytest

import run_miner_cli
from src.data_mining import ollama_adapter


@pytest.mark.parametrize(
    "base_url, endpoint",
    [
        ("https://provider.example", "https://provider.example/v1/chat/completions"),
        ("https://provider.example/v1/", "https://provider.example/v1/chat/completions"),
        ("https://provider.example/openai/v1", "https://provider.example/openai/v1/chat/completions"),
        ("https://provider.example/custom/chat/completions", "https://provider.example/custom/chat/completions"),
    ],
)
def test_compatible_provider_urls_and_portable_request(monkeypatch, base_url, endpoint):
    def respond(request, timeout):
        assert request.full_url == endpoint
        assert request.get_header("Authorization") == "Bearer sample-key"
        assert "Authorization" not in request.headers
        payload = json.loads(request.data)
        assert set(payload) == {"model", "messages", "stream"}
        assert payload["model"] == "provider-model"
        assert not payload["stream"]
        content = '```json\n{"action":"completed"}\n```'
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

    monkeypatch.setattr(ollama_adapter, "urlopen", respond)
    decide = ollama_adapter.openai_compatible_decider(
        "provider-model", base_url=base_url, api_key="sample-key",
    )
    assert decide("Make a JSON decision", {"goal": "Describe the data"}) == {
        "action": "completed",
    }


@pytest.mark.parametrize("gateway_url", [None, "http://127.0.0.1:8000/v1/"])
def test_ollama_modes_keep_their_existing_options(monkeypatch, gateway_url):
    def respond(request, timeout):
        payload = json.loads(request.data)
        assert payload["think"] is False
        message = {"content": '{"action":"completed"}'}
        if gateway_url:
            assert request.full_url == "http://127.0.0.1:8000/v1/chat/completions"
            assert request.get_header("Authorization") == "Bearer sample-key"
            assert payload["response_format"] == {"type": "json_object"}
            assert payload["num_ctx"] == 32_768 and payload["max_tokens"] == 1536
            reply = {"choices": [{"message": message}]}
        else:
            assert request.full_url == "http://127.0.0.1:11434/api/chat"
            assert request.get_header("Authorization") is None
            assert payload["format"] == "json"
            assert payload["options"]["num_ctx"] == 32_768
            reply = {"message": message}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(ollama_adapter, "urlopen", respond)
    decide = ollama_adapter.ollama_decider("local-model", gateway_url=gateway_url, api_key="sample-key")
    assert decide("Make a decision", {}) == {"action": "completed"}


def test_cli_uses_compatible_provider_without_starting_ollama(monkeypatch, tmp_path):
    source = tmp_path / "data.csv"
    source.write_text("category,value\na,2\nb,3\n", encoding="utf-8")
    monkeypatch.setattr(run_miner_cli, "__file__", str(tmp_path / "run_miner_cli.py"))
    monkeypatch.setattr(sys, "argv", [
        "run_miner_cli.py", str(source), "--goal", "Profile the dataset",
        "--api-base-url", "https://provider.example/v1", "--model", "example-model",
        "--api-json-mode",
    ])
    monkeypatch.setenv("MINER_API_KEY", "api-test-key")
    monkeypatch.setenv("MINER_GATEWAY_API_KEY", "different-gateway-key")

    def unexpected_ollama(model):
        pytest.fail("OpenAI-compatible mode must not start Ollama")

    def respond(request, timeout):
        assert request.get_header("Authorization") == "Bearer api-test-key"
        payload = json.loads(request.data)
        assert payload["response_format"] == {"type": "json_object"}
        state = json.loads(payload["messages"][1]["content"])
        assert state["goal"] == "Profile the dataset"
        assert state["latest"]["outputs"]["profile"]["dataset"]["rows"] == 2
        decision = {
            "action": "completed",
            "selected_attempt_id": "attempt-1",
            "goal_status": "met",
            "conclusion": "Two rows profiled.",
        }
        reply = {"choices": [{"message": {"content": json.dumps(decision)}}]}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(run_miner_cli, "ensure_ollama", unexpected_ollama)
    monkeypatch.setattr(ollama_adapter, "urlopen", respond)
    run_miner_cli.main()
    result_path, = (tmp_path / "miner_runs").glob("*/result.json")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["status"] == "completed"
    assert result["report"]["evaluation"]["rows"] == 2
