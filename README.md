# MINER

![Status](https://img.shields.io/badge/Status-Active_Development-2563EB?style=flat-square)

MINER is a tool-augmented agentic architecture pairing a fine-tuned LLM with dual retrieval modules (RAG + Web Search) and a deterministic CSV data mining engine to execute statistical ML pipelines, render interactive analytics dashboards, and deliver context-grounded summaries.

## Run the local chat

From the repository root, using the Python environment set up below:

```powershell
.\.venv\Scripts\python.exe .\run_miner_web.py
```

Open [MINER chat](http://127.0.0.1:8765). In **Settings**, choose a model for Main, Data mining, and Dashboard. Each role can use an installed Ollama model or its own OpenAI-compatible API connection. For that role, enter the base URL, optional key, and the provider’s exact model ID. Enable JSON mode if the provider supports it.

MINER profiles an attached CSV or XLSX before the main model plans the analysis. The main model uses the profile and recent messages to brief the mining model. The dashboard model then receives a presentation brief and the completed analysis results. New analyses include a dashboard by default, and you can follow up on the results in the same chat. The dashboard model writes the HTML, CSS, and JavaScript for each run using the available mining results. MINER embeds this source in a sandbox directly in the chat and provides the chat palette and a pinned, local Chart.js bundle. External resources are blocked. Open Activity to see elapsed time by phase. If dashboard generation fails, the analysis and its results remain available.

Settings, uploads, and run artifacts are kept in the ignored `.miner-chat` directory. Chat history is stored in the browser. Windows uses DPAPI to protect saved keys under your Windows account. On other platforms, keys stay in memory until the server stops. With a remote provider selected, relevant prompts and analysis context are sent to that provider.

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

MINER loads and profiles the dataset and runs mining tools locally. The selected model endpoint receives the goal and run state, which can include profile values and aggregate results. The CLI prints the path to `miner_runs/<run-id>/result.json`. Read the ordered `operations` array for each successful tool call, its resolved arguments and full output, and any associated attempt ID and evaluation. This includes the initial profile, unselected models, and complete aggregate tables. Use `selected_attempt_id` to locate the primary result and `attempt_history` to inspect tool failures. For supervised runs, candidate evaluations include train and validation metrics. When the selected candidate has a held-out test partition, `test_evaluation` contains its test metrics, training-derived baseline, and scored row count.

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

### Dashboard preview

Run the dashboard stage after MINER writes its structured result. The presentation
brief comes from the coordinating model in production. The CLI accepts it
directly for local testing.

```powershell
.\.venv\Scripts\python.exe .\run_dashboard_cli.py ".\miner_runs\RUN_ID\result.json" --brief "Show the most useful comparisons and distributions."
```

Open the generated `dashboard.html` in a browser. By default Qwen writes the
HTML, CSS, and JavaScript for the dashboard. The wrapper supplies successful
MINER results inside a sandboxed iframe with an opaque origin. The preview uses
inline code and browser APIs, and its content policy blocks external resources
and network requests.

For chat integration, use `generate_dashboard_code(decide, brief=..., result=...)`
and `render_code_preview` from `src.dashboard.codegen`. Keep generated markup inside
the sandboxed preview. Use `--mode spec` for the fixed chart renderer and
`plan_dashboard` for its validated data-driven view format.
