"""Streaming and structured requests for the local chat application."""

import json
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

from src.data_mining.ollama_adapter import (
    ModelOutputLimit,
    _chat_completions_url,
    _parse_json_content,
    encode_temporal,
)


DEFAULT_CONTEXT = 32768
MAX_TOKEN_SETTING = 2_147_483_647


def input_budget(context, output):
    """Reserve input space even when the saved output ceiling is very high."""
    return (context - min(output, context // 2, 8192)) * 3


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def ollama_models():
    try:
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=3) as response:
            return sorted(item["name"] for item in json.load(response)["models"])
    except (OSError, ValueError, KeyError, TypeError):
        return []


def ollama_model_limits(model):
    """Read the text model's declared limits without loading its weights."""
    request = Request(
        "http://127.0.0.1:11434/api/show",
        data=json.dumps({"model": model}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with build_opener(NoRedirect()).open(request, timeout=4) as response:
            info = json.load(response)["model_info"]
        architecture = info.get("general.architecture")
        context = info.get(f"{architecture}.context_length")
        output = info.get(f"{architecture}.max_output_tokens", info.get("general.max_output_tokens"))
        return {
            "context": context if type(context) is int and context > 0 else None,
            "output": output if type(output) is int and output > 0 else None,
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {"context": None, "output": None}


class ChatConnection:
    def __init__(self, profile, connection):
        self.model = profile["model"]
        selected = profile["provider"]
        self.local = selected == "ollama"
        if not self.model:
            raise ValueError("Choose a model for this role in Settings.")
        limits = ollama_model_limits(self.model) if self.local else {"context": None, "output": None}
        self.context = profile["context"] or limits["context"] or DEFAULT_CONTEXT
        if limits["context"]:
            self.context = min(self.context, limits["context"])
        self.output = min(self.context, profile["output"] or self.context, limits["output"] or self.context)
        self.api_output_configured = profile["output"] is not None
        provider = {} if self.local else connection
        if not self.local and not provider["url"]:
            raise ValueError("Set the base URL for the selected API connection.")
        self.endpoint = ("http://127.0.0.1:11434/api/chat" if self.local
                         else _chat_completions_url(provider["url"]))
        self.key = provider.get("key")
        self.json_mode = provider.get("json_mode", False)
        self.output_parameter = provider.get("output_parameter", "max_tokens")

    def request(self, messages, *, stream, schema=None, structured=False):
        prompt_bytes = sum(len(message["content"].encode("utf-8")) + 48 for message in messages)
        schema_bytes = len(json.dumps(schema).encode("utf-8")) if schema else 0
        reserved = min(1024, max(256, self.context // 32))
        remaining = self.context - reserved - (prompt_bytes + schema_bytes + 2) // 3
        if remaining < 1:
            raise ValueError("This request leaves too little context for the model response.")
        output = min(self.output, remaining)
        payload = {"model": self.model, "messages": messages, "stream": stream}
        if self.local:
            payload["options"] = {"num_ctx": self.context, "num_predict": output}
            if structured:
                payload.update(think=False, format=schema or "json")
                payload["options"]["temperature"] = 0
        else:
            if self.api_output_configured:
                payload[self.output_parameter] = output
            if structured and self.json_mode:
                payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        request = Request(self.endpoint, data=json.dumps(payload).encode(), headers=headers)
        try:
            return build_opener(NoRedirect()).open(request, timeout=3600)
        except HTTPError as exc:
            exc.close()
            raise ValueError(f"Model provider returned HTTP {exc.code}. Check the API URL, model and key.") from exc

    def structured(self, messages, schema=None):
        with self.request(messages, stream=False, structured=True, schema=schema) as response:
            reply = json.load(response)
        try:
            if self.local:
                message, finish = reply["message"], reply.get("done_reason")
            else:
                choice = reply["choices"][0]
                message, finish = choice["message"], choice.get("finish_reason")
            decision = _parse_json_content(message["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("The provider returned an invalid model response.") from exc
        if finish == "length":
            raise ModelOutputLimit("The model reached its output limit. Return a shorter structured response.")
        return decision

    def decider(self, prompt, state, schema=None):
        if not self.local and not self.json_mode:
            prompt += "\nReturn a single JSON object."
        return self.structured([
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(
                state, ensure_ascii=False, allow_nan=False, default=encode_temporal
            )},
        ], schema)

    def stream(self, messages):
        finished = False
        with self.request(messages, stream=True) as response:
            for raw in response:
                line = raw.decode().strip()
                if not line or (not self.local and not line.startswith("data:")):
                    continue
                if not self.local:
                    line = line[5:].strip()
                    if line == "[DONE]":
                        finished = True
                        break
                packet = json.loads(line)
                if packet.get("error"):
                    raise ValueError("The model provider reported a streaming error.")
                if self.local:
                    yield packet.get("message", {}).get("content")
                    if packet.get("done"):
                        finished = True
                        if packet.get("done_reason") == "length":
                            raise ValueError("The model reached its output limit before finishing the reply.")
                        break
                elif packet.get("choices"):
                    choice = packet["choices"][0]
                    yield choice.get("delta", {}).get("content")
                    if choice.get("finish_reason") == "length":
                        raise ValueError("The model reached its output limit before finishing the reply.")
                    finished = finished or bool(choice.get("finish_reason"))
        if not finished:
            raise ValueError("The model stream closed before completion.")
