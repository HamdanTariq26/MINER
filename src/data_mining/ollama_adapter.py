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

def ollama_decider(model, *, num_ctx=8192, show_actions=False):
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
            "format": "json",
            "think": False,
            "options": {
                "temperature": 0,
                "num_ctx": num_ctx,
                "num_predict": 1536,
            },
        }
        request = Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=300) as response:
            reply = json.load(response)

        content = reply["message"]["content"]
        if show_actions:
            print(content, flush=True)

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            # The loop treats a non-object response as a decision error.
            return None

    return decide
