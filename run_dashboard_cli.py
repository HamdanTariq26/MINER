"""Generate an interactive dashboard preview from a completed MINER run."""

import argparse
import json
from pathlib import Path

from src.dashboard.codegen import CODE_SCHEMA, generate_dashboard_code, render_code_preview
from src.dashboard.planning import plan_dashboard
from src.dashboard.rendering import render_preview
from src.data_mining.ollama_adapter import ollama_decider


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--brief", required=True)
    parser.add_argument("--model", default="qwen3-coder:30b")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("code", "spec"), default="code")
    parser.add_argument("--timeout", type=int, default=900, help="Ollama timeout in seconds")
    parser.add_argument("--max-output-tokens", type=int, default=32000, help="Code generation token limit")
    args = parser.parse_args()
    if not 0 < args.max_output_tokens < 32_768:
        parser.error("--max-output-tokens must be between 1 and 32767.")
    if args.timeout <= 0:
        parser.error("--timeout must be positive.")
    output = args.output or args.result.with_name("dashboard.html")
    result = json.loads(args.result.read_text(encoding="utf-8"))
    print(f"Waiting for {args.model} to generate the dashboard (timeout: {args.timeout}s)...", flush=True)
    try:
        if args.mode == "code":
            dashboard = generate_dashboard_code(
                ollama_decider(
                    args.model, max_output_tokens=args.max_output_tokens,
                    timeout=args.timeout, json_schema=CODE_SCHEMA,
                ),
                brief=args.brief, result=result,
            )
            html = render_code_preview(dashboard)
        else:
            dashboard = plan_dashboard(
                ollama_decider(args.model, timeout=args.timeout),
                brief=args.brief, result=result,
            )
            html = render_preview(dashboard)
    except TimeoutError as exc:
        raise RuntimeError(
            f"Ollama did not respond within {args.timeout}s. Increase --timeout for slower runs."
        ) from exc
    output.write_text(html, encoding="utf-8")
    print(f"Dashboard preview: {output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Dashboard stopped: {exc}") from exc
