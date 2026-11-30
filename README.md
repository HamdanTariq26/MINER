# MINER
<<<<<<< HEAD

=======
>>>>>>> origin/dev
![Status](https://img.shields.io/badge/Status-Active_Development-2563EB?style=flat-square)

MINER is a tool-augmented agentic architecture pairing a fine-tuned LLM with dual retrieval modules (RAG + Web Search) and a deterministic CSV data mining engine to execute statistical ML pipelines, render interactive analytics dashboards, and deliver context-grounded summaries.

## Set up the CLI

From the repository root in PowerShell, create a Python 3.12 environment and install the project dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Replace `C:\Data\sample.csv` in the examples below with the path to your CSV or XLSX file. MINER prompts for the dataset path and goal if you omit them.

## Run with MarkhorGate

MarkhorGate is a separately hosted gateway. If you have access, use a model ID available to your account. The CLI reads `MINER_GATEWAY_API_KEY` or prompts for your MarkhorGate API key without echoing it.

```powershell
$gateway = "https://falcon.tail3fab37.ts.net"
.\.venv\Scripts\python.exe .\run_miner_cli.py "C:\Data\sample.csv" `
  --goal "Compare the baseline and two classifiers for the target column churn." `
  --gateway-url $gateway `
  --model YOUR_MARKHORGATE_MODEL_ID
```

## Run with an OpenAI-compatible API

Use the provider's Chat Completions base URL and exact model ID. The CLI reads `MINER_API_KEY` or prompts for the provider's key without echoing it. For an endpoint that requires no authentication, press Enter at the key prompt.

```powershell
.\.venv\Scripts\python.exe .\run_miner_cli.py "C:\Data\sample.csv" `
  --goal "Compare monthly totals and explain what changed." `
  --api-base-url https://api.openai.com/v1 `
  --model YOUR_MODEL_ID
```

Add `--api-json-mode` when the selected provider and model support JSON mode. For direct local Ollama, omit both URL flags and use an installed Ollama model.

MINER loads and profiles the dataset and runs mining tools locally. The selected model endpoint receives the goal and run state, which can include profile values and aggregate results. The CLI prints the conclusion and saves the selected report, full result, and attempt history in `miner_runs/<run-id>/result.json`.

## CLI arguments

| Argument | Purpose | Default |
| --- | --- | --- |
| `dataset` | Path to an existing CSV or XLSX file. | Interactive prompt |
| `--goal TEXT` | Plain-language analysis request. | Interactive prompt |
| `--model ID` | Model ID on the selected backend. Required with `--api-base-url`. | `qwen3.8:27b-q4_K_M` for local Ollama and MarkhorGate |
| `--gateway-url URL` | MarkhorGate base URL, with or without the trailing `/v1`. | Local Ollama when both URL flags are omitted |
| `--api-base-url URL` | OpenAI-compatible Chat Completions base URL. Use this or `--gateway-url`. | Local Ollama when both URL flags are omitted |
| `--api-json-mode` | Request JSON mode from the OpenAI-compatible API. Requires `--api-base-url`. | Off |
| `--target-unit UNIT` | Unit to include in supervised reports, such as `USD` or `meters`. | Unspecified |
| `--max-turns N` | Maximum number of model tool turns before the final completion request. Use a positive integer. | `8` |
| `-h`, `--help` | Show CLI usage. | |

See [MINER examples](example/README.md) for dataset-specific prompts, sample commands, and reference results.
