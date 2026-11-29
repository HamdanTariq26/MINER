import json
from urllib.request import Request, urlopen

from datetime import date, datetime, time, timedelta

import pandas as pd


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
    model, *, num_ctx=8192, show_actions=False, gateway_url=None, api_key=None
):
    if gateway_url and not api_key:
        raise ValueError("A MarkhorGate API key is required.")

    headers = {"Content-Type": "application/json"}
    if gateway_url:
        base_url = gateway_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url += "/v1"
        endpoint = f"{base_url}/chat/completions"
        headers["Authorization"] = f"Bearer {api_key}"
    else:
        endpoint = "http://127.0.0.1:11434/api/chat"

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
            "think": False,
        }

        if gateway_url:
            payload.update(
                response_format={"type": "json_object"},
                temperature=0,
                num_ctx=num_ctx,
                max_tokens=1536,
            )
        else:
            payload.update(
                format="json",
                options={
                    "temperature": 0,
                    "num_ctx": num_ctx,
                    "num_predict": 1536,
                },
            )

        request = Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        with urlopen(request, timeout=300) as response:
            reply = json.load(response)

        message = reply["choices"][0]["message"] if gateway_url else reply["message"]
        content = message["content"]
        if show_actions:
            print(content, flush=True)

        return _parse_json_content(content)

    return decide
