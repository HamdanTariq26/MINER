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

import argparse
import json
import os
import subprocess
import time
from getpass import getpass
from pathlib import Path
from tempfile import mkdtemp
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from src.data_mining.ollama_adapter import (
    encode_temporal,
    ollama_decider,
    openai_compatible_decider,
)
from src.data_mining.reasoning_loop import run_miner


DEFAULT_MODEL = "qwen3.8:27b"
OLLAMA_URL = "http://127.0.0.1:11434"


def installed_models():
    with urlopen(f"{OLLAMA_URL}/api/tags", timeout=2) as response:
        return {model["name"] for model in json.load(response)["models"]}


def ensure_ollama(model):
    try:
        models = installed_models()
    except HTTPError:
        raise
    except (URLError, TimeoutError):
        print("Starting Ollama…", flush=True)
        subprocess.Popen(
            ["ollama", "serve"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        deadline = time.monotonic() + 20
        while True:
            try:
                models = installed_models()
                break
            except HTTPError:
                raise
            except (URLError, TimeoutError):
                if time.monotonic() >= deadline:
                    raise RuntimeError("Ollama did not start. Try `ollama serve`.")
                time.sleep(0.5)

    if model not in models:
        available = ", ".join(sorted(models)) or "(none)"
        raise RuntimeError(
            f"Ollama does not have {model!r}. Installed models: {available}"
        )


def main():
    parser = argparse.ArgumentParser(description="Run MINER on a local dataset.")
    parser.add_argument("dataset", nargs="?", help="Path to a CSV or XLSX file")
    parser.add_argument("--goal", help="Plain-language request")
    parser.add_argument("--model", help=f"Provider model ID (Ollama default: {DEFAULT_MODEL})")
    parser.add_argument("--target-unit", help="Optional unit for the target column")
    parser.add_argument("--max-turns", type=int, default=8)
    provider = parser.add_mutually_exclusive_group()
    provider.add_argument("--gateway-url", help="MarkhorGate base URL, with or without /v1")
    provider.add_argument("--api-base-url", help="OpenAI-compatible Chat Completions base URL")
    parser.add_argument(
        "--api-json-mode", action="store_true",
        help="Request JSON mode from an OpenAI-compatible API that supports it",
    )
    args = parser.parse_args()
    if args.api_base_url and not args.model:
        parser.error("--api-base-url requires --model.")
    if args.api_json_mode and not args.api_base_url:
        parser.error("--api-json-mode requires --api-base-url.")
    model = args.model or DEFAULT_MODEL

    dataset = args.dataset or input("Dataset path: ")
    source = Path(dataset.strip().strip('"')).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() not in {".csv", ".xlsx"}:
        parser.error("Give the path to an existing CSV or XLSX file.")

    goal = (args.goal or input("What do you want MINER to do? ")).strip()
    if not goal:
        parser.error("Enter a goal.")
    if args.max_turns < 1:
        parser.error("--max-turns must be at least 1.")

    if args.api_base_url:
        api_key = os.environ.get("MINER_API_KEY")
        if api_key is None:
            api_key = getpass("Provider API key (Enter if none): ")
        model_decide = openai_compatible_decider(
            model,
            base_url=args.api_base_url,
            api_key=api_key.strip(),
            json_mode=args.api_json_mode,
            show_actions=True,
        )
    else:
        api_key = None
        if args.gateway_url:
            api_key = os.environ.get("MINER_GATEWAY_API_KEY") or getpass(
                "MarkhorGate API key: "
            ).strip()
        else:
            ensure_ollama(model)
        model_decide = ollama_decider(
            model,
            show_actions=True,
            gateway_url=args.gateway_url,
            api_key=api_key,
        )

    runs_dir = Path(__file__).resolve().parent / "miner_runs"
    runs_dir.mkdir(exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=runs_dir))

    started = time.perf_counter()
    model_seconds = 0.0

    def decide(prompt, state):
        nonlocal model_seconds
        latest = state["latest"]
        if "failure" in latest:
            failure = latest["failure"]
            print(f"\nTool error ({failure['tool']}): {failure['error']}", flush=True)
        if "decision_error" in latest:
            print(f"\nPlan error: {latest['decision_error']}", flush=True)

        print(
            f"\nWaiting for {model} "
            f"({state['remaining_tool_turns']} tool turns left)…",
            flush=True,
        )
        model_start = time.perf_counter()
        try:
            return model_decide(
                prompt + "\nFor default import settings, call load_dataset with "
                '"arguments": {}. MINER already has the uploaded file.',
                state,
            )
        finally:
            model_seconds += time.perf_counter() - model_start

    print(f"Run directory: {run_dir}", flush=True)
    payload = run_miner(
        decide,
        source=source,
        storage_dir=run_dir / "artifacts",
        goal=goal,
        target_unit=args.target_unit,
        max_tool_turns=args.max_turns,
        profile_first=True,
    )

    elapsed = time.perf_counter() - started
    payload["timing"] = {"total_seconds": round(elapsed, 3), "model_seconds": round(model_seconds, 3)}
    print(f"Mining run: {elapsed:.1f}s including {model_seconds:.1f}s waiting for the model.")
    result_path = run_dir / "result.json"
    result_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=encode_temporal,
        ),
        encoding="utf-8",
    )

    print(f"Structured result: {result_path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"MINER stopped: {exc}") from exc
