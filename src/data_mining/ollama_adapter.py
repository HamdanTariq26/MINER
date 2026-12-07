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
from datetime import date, datetime, time, timedelta
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pandas as pd


class ModelOutputLimit(ValueError):
    """A provider stopped before finishing its structured response."""



def encode_temporal(value):
    if value is pd.NaT:
        return None
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        duration = value if isinstance(value, pd.Timedelta) else pd.Timedelta(value)
        return duration.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

def _parse_json_content(content):
    """Parse JSON from model text, stripping optional markdown code fences."""
    if not isinstance(content, str):
        return None
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        # The loop treats a non-object response as a decision error.
        return None


def ollama_decider(
    model, *, num_ctx=32_768, max_output_tokens=1536, show_actions=False,
    gateway_url=None, api_key=None, timeout=300, json_schema=None,
):
    if gateway_url and not api_key:
        raise ValueError("A MarkhorGate API key is required.")

    if gateway_url:
        base_url = gateway_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url += "/v1"
        return _chat_decider(
            model,
            _chat_completions_url(base_url),
            {
                "think": False,
                "response_format": (
                    {"type": "json_object"} if json_schema is None else {
                        "type": "json_schema",
                        "json_schema": {"name": "response", "schema": json_schema},
                    }
                ),
                "temperature": 0,
                "num_ctx": num_ctx,
                "max_tokens": max_output_tokens,
            },
            compatible=True,
            api_key=api_key,
            show_actions=show_actions,
            timeout=timeout,
        )

    return _chat_decider(
        model,
        "http://127.0.0.1:11434/api/chat",
        {
            "think": False,
            "format": json_schema if json_schema is not None else "json",
            "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": max_output_tokens},
        },
        compatible=False,
        api_key=None,
        show_actions=show_actions,
        timeout=timeout,
    )


def openai_compatible_decider(model, *, base_url, api_key=None, json_mode=False,
                             show_actions=False):
    """Build a MINER decision callback for a Chat Completions endpoint."""
    options = {"response_format": {"type": "json_object"}} if json_mode else {}
    return _chat_decider(
        model,
        _chat_completions_url(base_url),
        options,
        compatible=True,
        api_key=api_key,
        show_actions=show_actions,
    )


def _chat_completions_url(base_url):
    url = base_url.strip().rstrip("/")
    parts = urlsplit(url)
    if (
        parts.scheme not in {"https", "http"} or not parts.hostname
        or parts.username is not None or parts.password is not None
        or parts.query or parts.fragment
    ):
        raise ValueError("Use an HTTP(S) API URL without credentials, a query, or a fragment.")
    if parts.path.endswith("/chat/completions"):
        return url
    if not parts.path:
        url += "/v1"
    return f"{url}/chat/completions"


def _chat_decider(model, endpoint, options, *, compatible, api_key, show_actions, timeout=300):
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Supply a model name.")

    def decide(prompt, state):
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        state,
                        ensure_ascii=False,
                        allow_nan=False,
                        default=encode_temporal,
                    ),
                },
            ],
            "stream": False,
            **options,
        }

        request = Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        if api_key:
            request.add_unredirected_header("Authorization", f"Bearer {api_key}")
        with urlopen(request, timeout=timeout) as response:
            reply = json.load(response)

        try:
            message = reply["choices"][0]["message"] if compatible else reply["message"]
            content = message["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Model API response did not contain a chat message.") from exc
        if show_actions:
            print(content, flush=True)

        parsed = _parse_json_content(content)
        if isinstance(options.get("format"), dict) and reply.get("done_reason") == "length":
            limit = options["options"]["num_predict"]
            raise ValueError(
                f"Ollama truncated the dashboard at the {limit}-token generation limit. "
                "Try a narrower brief or increase --max-output-tokens."
            )
        return parsed

    return decide
