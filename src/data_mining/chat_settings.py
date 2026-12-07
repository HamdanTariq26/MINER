"""Machine-local configuration for the three model roles and API connections."""

import base64
import ctypes
import json
import os
from copy import deepcopy
from ctypes import wintypes
from threading import Lock
from urllib.parse import urlsplit

from src.data_mining.chat_connection import MAX_TOKEN_SETTING
from src.data_mining.ollama_adapter import _chat_completions_url


ROLES = ("main", "mining", "dashboard")
DEFAULTS = {
    "roles": {
        role: {"provider": "ollama", "model": "", "context": None, "output": None}
        for role in ROLES
    },
    "providers": {role: {"url": "", "json_mode": False} for role in ROLES},
    "history_chars": None,
    "tool_turns": 8,
}


class Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_char))]


def protect(data, *, decrypt=False):
    """Use Windows DPAPI under the account running this process."""
    buffer = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char)))
    result = Blob()
    crypt32 = ctypes.windll.crypt32
    operation = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise OSError("Windows could not access the locally protected API key.")
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(result.data, ctypes.c_void_p))


def limit(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be between {low:,} and {high:,}.")
    return value


class ChatSettings:
    def __init__(self, path):
        self.path = path
        self.lock = Lock()
        self.session_keys = {}
        if path.exists():
            self.config = json.loads(path.read_text(encoding="utf-8"))
            self.config.pop("dashboard_mode", None)
            old_providers = self.config["providers"]
            if isinstance(old_providers, list):
                providers = {}
                for index, role in enumerate(ROLES):
                    profile = self.config["roles"][role]
                    selected = profile["provider"]
                    slot = index if selected == "ollama" else int(selected)
                    providers[role] = deepcopy(old_providers[slot])
                    if selected != "ollama":
                        profile["provider"] = "api"
                self.config["providers"] = providers
        else:
            self.config = deepcopy(DEFAULTS)

    def public(self):
        with self.lock:
            config = deepcopy(self.config)
            for role, provider in config["providers"].items():
                provider["has_key"] = bool(provider.pop("protected_key", None) or self.session_keys.get(role))
            return config

    def snapshot(self):
        with self.lock:
            config = deepcopy(self.config)
            for role, provider in config["providers"].items():
                encrypted = provider.pop("protected_key", None)
                if config["roles"][role]["provider"] == "api":
                    provider["key"] = (protect(base64.b64decode(encrypted), decrypt=True).decode()
                                       if encrypted and os.name == "nt" else self.session_keys.get(role))
            return config

    def save(self, submitted):
        with self.lock:
            config = deepcopy(DEFAULTS)
            keys = self.session_keys.copy()
            history = submitted["history_chars"]
            config["history_chars"] = None if history is None else limit(history, 1000, MAX_TOKEN_SETTING, "History characters")
            config["tool_turns"] = limit(submitted["tool_turns"], 1, 32, "Mining tool turns")
            for role in ROLES:
                incoming = submitted["providers"][role]
                url = incoming["url"].strip().rstrip("/")
                if url:
                    _chat_completions_url(url)
                    parts = urlsplit(url)
                    if parts.scheme == "http" and parts.hostname not in {"localhost", "127.0.0.1", "::1"}:
                        raise ValueError("Remote API connections require HTTPS.")
                output_parameter = incoming.get("output_parameter", "max_tokens")
                if output_parameter not in {"max_tokens", "max_completion_tokens"}:
                    raise ValueError("Choose a supported API output limit parameter.")
                provider = {
                    "url": url, "json_mode": incoming.get("json_mode") is True,
                    "output_parameter": output_parameter,
                }
                old = self.config["providers"][role]
                key = incoming.get("key", "").strip()
                if key and url:
                    if os.name == "nt":
                        provider["protected_key"] = base64.b64encode(protect(key.encode())).decode()
                    else:
                        keys[role] = key
                elif not url or incoming.get("clear") or old["url"] != url:
                    keys.pop(role, None)
                elif old.get("protected_key"):
                    provider["protected_key"] = old["protected_key"]
                config["providers"][role] = provider

            for role in ROLES:
                profile = submitted["roles"][role]
                provider = profile["provider"]
                if provider not in {"ollama", "api"}:
                    raise ValueError("Choose a model provider for each role.")
                if provider != "ollama" and not config["providers"][role]["url"]:
                    raise ValueError("Enter a base URL for the API connection used by a role.")
                context = profile["context"]
                output = profile["output"]
                config["roles"][role] = {
                    "provider": provider,
                    "model": profile["model"].strip(),
                    "context": None if context is None else limit(context, 2048, MAX_TOKEN_SETTING, "Context window"),
                    "output": None if output is None else limit(output, 1, MAX_TOKEN_SETTING, "Output tokens"),
                }
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(config, indent=2), encoding="utf-8")
            temporary.replace(self.path)
            self.config = config
            self.session_keys = keys
